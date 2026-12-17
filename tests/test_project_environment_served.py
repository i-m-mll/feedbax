"""Studio opened on a project inside a uv project computes with that project's package, edits included."""

from hashlib import sha256
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import shutil
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, OpenerDirector, Request, build_opener

import pytest

from feedbax.desktop.control import call_ticket
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_provenance
from feedbax.project_location import ProjectFolderLocation
from tests.support.checked_runs import checked_train_runs, window_request
from tests.support.bytecode_store import share_store
from tests.support.environment_project import (
    OPERATION, PACKAGE_SOURCE, analysis_step, environment_project, trained_project,
)
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.host import wait_until
from tests.support.refusals import placed

_SETTLED = {"succeeded", "failed", "cannot_run"}


class _Studio:
    """A window on the project ``ticket`` opens, with the session its exchange gives."""

    def __init__(self, ticket: dict):
        self.origin = ticket["origin"]
        self.client: OpenerDirector = build_opener(HTTPCookieProcessor(CookieJar()))
        exchange = Request(f"{self.origin}/_desktop/exchange", method="POST",
                           headers={"Origin": self.origin, "X-Feedbax-Ticket": ticket["ticket"]})
        with self.client.open(exchange, timeout=HANG_SECONDS) as response:
            self.project_id = response.headers["X-Feedbax-Project"]
        self.base = f"{self.origin}/api"
        self.project = f"{self.base}/projects/{self.project_id}"

    def get(self, url: str, **query):
        with self.client.open(url + (f"?{urlencode(query)}" if query else ""), timeout=HANG_SECONDS) as response:
            return json.load(response)

    def open(self, path: str, body: dict | None = None):
        return self.client.open(window_request(self.base + path, body, self.origin), timeout=HANG_SECONDS)

    def answering(self) -> bool:
        try:
            return self.get(f"{self.base}/health")["status"] == "ready"
        except (URLError, OSError):
            return False

    def window(self) -> tuple[str, dict]:
        with self.open(f"/projects/{self.project_id}/op/readProject", {}) as response:
            revision = json.load(response)["revision"]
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
            with self.client.open(Request(
                f"{self.project}/train-runs", data=body,
                headers={"Origin": self.origin, "content-type": "application/json"},
            ), timeout=HANG_SECONDS) as response:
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
    "a fresh uv environment is synced, the Service starts a backend in it, and a model trains, evaluates and is analyzed "
    "by real workers; measured floor about 60 s on an M-series Mac with a warm uv and JAX cache",
)
def test_studio_opened_on_a_uv_project_runs_its_package(tmp_path, monkeypatch, shared_bytecode_store):
    """Caught: the package resolving only when installed into Studio's own environment (issue 3ccdba2), a Host that
    needs the package to publish, opening by copying, stale plans after a module is added, and a typo taking Studio
    down."""
    repository = tmp_path / "repository"
    folder = environment_project(repository, trained_project())
    home = addressed_home(tmp_path / "home")
    share_store(home.paths, shared_bytecode_store)
    monkeypatch.setenv("UV_OFFLINE", "1")
    host = HostClient(home.paths.host, interpreter=None)
    try:
        service = service_at(home)
        studio = _Studio(call_ticket(service.control, {"project_folder": str(folder)}, timeout=HANG_SECONDS))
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
        assert not list(home.paths.instance_root.rglob("*.feedbax")), "opening the project copied it under the home"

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
        end_service(home.paths)
        host.shutdown()
    shutil.rmtree(repository / ".venv")
