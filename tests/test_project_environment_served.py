"""Studio opened on a project inside a uv project computes with that project's package, edits included."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import pytest

from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient
from feedbax.host.io import OWNER_ENV
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_provenance
from feedbax.project_location import ProjectFolderLocation
from tests.support.checked_runs import checked_train_runs
from tests.support.environment_project import (
    COMPONENT, OPERATION, PACKAGE_SOURCE, analysis_step, environment_project, trained_project,
)
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.refusals import placed

REPO = Path(__file__).resolve().parents[1]
_SETTLED = {"succeeded", "failed", "cannot_run"}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _Studio:
    def __init__(self, port: int, project_id: str):
        self.base = f"http://127.0.0.1:{port}/api"
        self.project_id = project_id
        self.project = f"{self.base}/projects/{project_id}"

    def get(self, url: str, **query):
        with urlopen(url + (f"?{urlencode(query)}" if query else ""), timeout=HANG_SECONDS) as response:
            return json.load(response)

    def open(self, path: str):
        return urlopen(self.base + path, timeout=HANG_SECONDS)

    def answering(self) -> bool:
        try:
            return self.get(f"{self.base}/health")["status"] == "ready"
        except (URLError, OSError):
            return False

    def window(self) -> tuple[str, dict]:
        revision = self.get(self.project)["revision"]
        return revision, checked_train_runs(self.open, self.project_id, revision)["window_map"]

    def problems(self) -> list | None:
        """The plan's problems, or None when a restart of the backend closes its connection first."""
        try:
            return self.window()[1]["problems"]
        except (EOFError, URLError, OSError):
            return None

    def status(self, steps: tuple[str, ...]) -> dict[str, set[str]]:
        status: dict[str, set[str]] = {step: set() for step in steps}
        for row in self.window()[1]["rows"]:
            if row["key"]["step"] in status:
                status[row["key"]["step"]].add(row["status"])
        return status

    def run(self, *steps: str) -> dict[str, set[str]]:
        revision, window = self.window()
        body = json.dumps({
            "revision": revision, "token": f"served-{os.getpid()}-{'-'.join(steps)}",
            "run_keys": [row["key"] for row in window["rows"] if row["key"]["step"] in steps],
        }).encode()
        try:
            with urlopen(Request(f"{self.project}/train-runs", data=body, headers={"content-type": "application/json"}),
                         timeout=HANG_SECONDS) as response:
                assert response.status == 202
        except HTTPError as error:
            raise AssertionError(error.read().decode()) from error
        return wait_until(lambda: self.settled(steps))

    def settled(self, steps: tuple[str, ...]) -> dict[str, set[str]] | None:
        status = self.status(steps)
        return status if all(found and found <= _SETTLED for found in status.values()) else None

    def components(self) -> set[str]:
        return {entry["name"] for entry in self.get(f"{self.base}/components")["data"]["components"]}

    def plans(self, step: str) -> bool:
        try:
            _, window = self.window()
        except (EOFError, OSError):
            return False
        return any(row["key"]["step"] == step for row in window["rows"]) and not any(
            placed(problem, "step") == step for problem in window["problems"]
        )


@pytest.mark.real_process(
    "a fresh uv environment is synced, a Studio backend starts in it, and a model trains, evaluates and is analyzed "
    "by real workers; measured floor about 60 s on an M-series Mac with a warm uv and JAX cache",
)
def test_studio_opened_on_a_uv_project_runs_its_package(tmp_path):
    """Caught: the package resolving only when installed into Studio's own environment (issue 3ccdba2), a Host that
    needs the package to publish, opening by copying, stale plans after a module is added, and a typo taking Studio
    down."""
    repository = tmp_path / "repository"
    folder = environment_project(repository, trained_project())
    home = tmp_path / "home"
    build = tmp_path / "dist"
    build.mkdir()
    (build / "index.html").write_text("<!doctype html>")
    backend = _free_port()
    log = (tmp_path / "launcher.log").open("wb")
    launcher = subprocess.Popen(
        [sys.executable, "-B", "-m", "scripts.studio_dev", "--home", str(home), "--port", str(_free_port()),
         "--backend-port", str(backend), "--preview-from", str(build), "--project", str(folder)],
        cwd=REPO, env=os.environ | {OWNER_ENV: str(os.getpid()), "UV_OFFLINE": "1"}, stdout=log, stderr=log,
    )
    studio = _Studio(backend, ProjectFolderLocation.selected(folder).project_id)
    host = HostClient(AppPaths.resolve(instance_root=home).host, interpreter=None)
    try:
        wait_until(lambda: studio.answering() or launcher.poll() is not None)
        assert launcher.poll() is None, (tmp_path / "launcher.log").read_text()
        assert studio.window()[1]["problems"] == []

        assert studio.run("train", "evaluate", "analysis") == {step: {"succeeded"} for step in ("train", "evaluate", "analysis")}
        host_pid = host.ping()["pid"]
        interpreter = (repository / ".venv" / "bin" / "python").absolute()
        jobs = host.jobs(project=ProjectFolderLocation.selected(folder).project_id)
        assert {Path(job["data"]["runtime"]) for job in jobs} == {interpreter}
        store = ImmutableArtifactBlobProvider(folder / "results")
        lock = sha256((repository / "uv.lock").read_bytes()).hexdigest()
        view = SuccessView(store)
        receipts = [view.read_attempt(job["id"]).receipt for job in jobs if job["state"] == "succeeded"]
        assert "environment-fixture" in {receipt.provider.distribution for receipt in receipts if receipt.provider}
        locks = {provenance.lock_sha256 for receipt in receipts
                 if (provenance := read_result_provenance(view.store, receipt)) is not None}
        assert locks == {lock}, "results were recorded against another environment's lock"
        assert not list(home.rglob("*.feedbax")), "opening the project copied it under the home"

        source = repository / PACKAGE_SOURCE / "__init__.py"
        original = source.read_text()
        (source.parent / "again.py").write_text(
            original[:original.index("class Readout")].replace("def speed(", "def speed_again("),
        )
        (folder / "steps" / "again.json").write_text(json.dumps(analysis_step(f"{OPERATION}_again", "evaluate")))
        wait_until(lambda: studio.plans("again"))
        assert host.ping()["pid"] == host_pid

        source.write_text(original + "\ndef broken(:\n")
        problems = wait_until(studio.problems)
        packaged = {problem.get("package") for problem in problems if problem["code"] != "blocked_input"}
        assert packaged == {"environment_fixture"}, problems
        assert len({(problem["code"], problem["detail"]) for problem in problems if placed(problem, "step") is None}) == 1, json.dumps(problems)
        source.write_text(original)
        wait_until(lambda: studio.answering() and studio.problems() == [])
    finally:
        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=HANG_SECONDS)
        log.close()
    shutil.rmtree(repository / ".venv")


@pytest.mark.real_process(
    "a fresh uv environment is synced, its project opens on a separate origin, and that origin comes back after "
    "the launcher exits and restarts",
)
def test_open_folder_from_studio_on_feedbax_alone_runs_the_folder_in_its_environment(tmp_path):
    """Caught: one environment displaces another, its project link goes to the wrong origin, or it disappears on reload."""
    folder = environment_project(tmp_path / "repository", trained_project())
    home = tmp_path / "home"
    build = tmp_path / "dist"
    build.mkdir()
    (build / "index.html").write_text("<!doctype html>")
    choice = tmp_path / "choice"
    choice.write_text(str(folder))
    # The launcher gives Studio a cache under its home, where uv would find no packages.
    cache = subprocess.run(
        ["uv", "cache", "dir"], check=True, timeout=HANG_SECONDS, capture_output=True, text=True,
    ).stdout.strip()
    backend, frontend = _free_port(), _free_port()
    log = (tmp_path / "launcher.log").open("wb")
    def launch():
        return subprocess.Popen(
            [sys.executable, "-B", "-m", "scripts.studio_dev", "--home", str(home), "--port", str(frontend),
             "--backend-port", str(backend), "--preview-from", str(build),
             "--folder-picker", f"{sys.executable} -B tests/support/folder_picker.py {choice}"],
            cwd=REPO, env=os.environ | {OWNER_ENV: str(os.getpid()), "UV_OFFLINE": "1", "UV_CACHE_DIR": cache},
            stdout=log, stderr=log,
        )

    launcher = launch()
    project_id = ProjectFolderLocation.selected(folder).project_id
    studio = _Studio(backend, project_id)
    host = HostClient(AppPaths.resolve(instance_root=home).host, interpreter=None)
    try:
        wait_until(lambda: studio.answering() or launcher.poll() is not None)
        assert launcher.poll() is None, (tmp_path / "launcher.log").read_text()
        assert COMPONENT not in studio.components()
        owner_pid = host.ping()["pid"]
        with urlopen(Request(f"{studio.base}/projects/open-folder", method="POST"), timeout=HANG_SECONDS) as response:
            opened = json.load(response)
        target = urlsplit(opened["location"])
        assert target.port not in (frontend, backend)
        assert target.query == urlencode({"project": project_id})
        environment = _Studio(target.port, project_id)
        wait_until(lambda: environment.answering() and COMPONENT in environment.components())
        assert COMPONENT not in studio.components()
        assert host.ping()["pid"] == owner_pid
        assert environment.window()[1]["problems"] == []
        (listed,) = studio.get(f"{studio.base}/projects")["projects"]
        assert (listed["project_id"], listed["place"], listed["location"]) == (project_id, "opened", opened["location"])
        with urlopen(opened["location"], timeout=HANG_SECONDS) as entry:
            assert entry.status == 200

        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=HANG_SECONDS)
        launcher = launch()
        wait_until(lambda: environment.answering() and studio.answering() or launcher.poll() is not None)
        assert launcher.poll() is None, (tmp_path / "launcher.log").read_text()
        assert environment.window()[1]["problems"] == []
        assert COMPONENT not in studio.components()
    finally:
        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=HANG_SECONDS)
        log.close()
    shutil.rmtree(tmp_path / "repository" / ".venv")
