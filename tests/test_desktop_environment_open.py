"""An installed Studio binds native windows to the right environment."""

from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.error import URLError
from urllib.parse import urldefrag
from urllib.request import HTTPCookieProcessor, Request, build_opener

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from feedbax.desktop import backends
from feedbax.desktop.backends import BackendRecord, Backends
from feedbax.desktop.control import Endpoint, call, connect
from feedbax.desktop.release import AppPaths
from feedbax.desktop.transport import DesktopTransport
from feedbax.host import HostClient
from feedbax.host.io import OWNER_ENV
from feedbax.project_environment import EnvironmentFailure, EnvironmentFault, UvProject, environment_root
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, analysis_step, environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


@pytest.fixture
def studio_root():
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        yield Path(workspace).resolve()


def test_the_native_open_uses_one_origin_per_environment_without_opening_a_refused_lock(tmp_path, studio_root, monkeypatch):
    """Caught: windows plan in the app's environment, or opening one environment replaces another."""
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    studio = tmp_path / "frontend"
    studio.mkdir()
    release = SimpleNamespace(resource={"studio": studio, "python": Path(sys.executable), "uv": tmp_path / "uv"}.__getitem__)
    sources = tmp_path / "sources"

    def folder(env, name):
        repo = sources / env
        project = repo / name
        project.mkdir(parents=True)
        (repo / "pyproject.toml").touch()
        (project / f"{name}.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
        return project

    first, second = folder("one", "first"), folder("one", "second")
    other, stale = folder("two", "other"), folder("stale", "stale")
    reason = "fixture dependency is missing from the lock"

    def resolve(project, **_):
        root = environment_root(project)
        if root == stale.parent:
            return EnvironmentFailure(EnvironmentFault.LOCK_STALE, root, reason)
        return UvProject(root, Path(sys.executable), tmp_path / "feedbax")

    started = []
    expected = {folder.name: ProjectFolderLocation.selected(folder) for folder in (first, second, other)}

    class Process:
        def __init__(self, _, root):
            started.append(Path(root))

        def wait(self):
            return None

        def close(self):
            pass

    def respond(path, action, *, body, timeout):
        record = BackendRecord.read(path.with_suffix(".json"))
        if action == "represented-project":
            (match,) = (value for value in expected.values() if value.project_id == body["project_id"])
            assert body["generation"] == record.generation
            return {"declaration": str(match.path / (match.path.name + ".feedbax"))}
        folder_path = Path(body["project_folder"]) if "project_folder" in body else Path(body["project_file"]).parent
        assert folder_path in {folder.path for folder in record.folders}
        return {"ticket": "issued", "origin": f"http://127.0.0.1:{record.port}", "generation": record.generation}

    monkeypatch.setattr(backends, "project_environment", resolve)
    monkeypatch.setattr(backends, "require_matching_host", lambda host: None)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_control", respond)
    supervisor = Backends(paths, release, lambda _: None)
    app = FastAPI()
    app.state.project_folders = ProjectFolderService(tmp_path / "projects")
    endpoint = Endpoint.create(32111)
    transport = DesktopTransport(app, endpoint)
    transport.register_ticket_route(lambda: False, backends=supervisor)

    async def unix(scope, receive, send):
        await transport({**scope, "server": ("/fixture/service.sock", None)}, receive, send)

    try:
        with TestClient(unix, base_url="http://localhost") as client:
            def open_folder(path):
                return client.post("/_desktop/ticket", json={"project_folder": str(path)})

            a, b, c = (open_folder(path) for path in (first, second, other))
            assert [reply.status_code for reply in (a, b, c)] == [200, 200, 200]
            aa, bb, cc = (reply.json() for reply in (a, b, c))
            assert aa["origin"] == bb["origin"]
            assert len({aa["origin"], cc["origin"], endpoint.origin}) == 3
            reopened = client.post("/_desktop/ticket", json={"project_id": expected["first"].project_id})
            assert reopened.status_code == 200 and reopened.json()["origin"] == aa["origin"]
            opened_file = client.post("/_desktop/ticket", json={"project_file": str(second / "second.feedbax")})
            assert opened_file.status_code == 200 and opened_file.json()["origin"] == aa["origin"]
            refused = open_folder(stale)
            assert refused.status_code == 422 and reason in refused.json()["detail"]
            assert started == [first.parent, other.parent]
            represented = client.post("/_desktop/represented-project", json={
                "project_id": expected["first"].project_id, "folder_identity": expected["first"].identity,
                "generation": aa["generation"],
            })
            assert represented.json()["declaration"] == str(first / "first.feedbax")
    finally:
        supervisor.close()


def _serve_fixture(root: Path, uv: Path) -> None:
    import asyncio

    from feedbax import revision
    from feedbax.desktop import remote_runs
    from feedbax.desktop.__main__ import _serve
    from feedbax.desktop.control import bind_studio
    from feedbax.web.rules import rules_process

    contents = Path(sys.executable).resolve().parent.parent
    release = SimpleNamespace(
        contents=contents, digest="fixture",
        resource={
            "uv": uv, "python": Path(sys.executable), "studio": root / "studio", "dependencies": root / "dependencies",
        }.__getitem__,
        document={"source_commit": "fixture", "dependency_manifest_sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"},
    )
    revision.assert_feedbax_revision_exact = lambda _: "fixture"
    remote_runs.load_remote_runs = lambda *_: None
    paths = AppPaths.resolve(instance_root=root)
    paths.configure_studio()
    os.environ["FEEDBAX_DESKTOP_RELEASE_ROOT"] = str(contents)
    os.chdir(paths.workspace)
    with bind_studio(paths) as listener, rules_process({Endpoint(listener.getsockname()[1], "").origin}) as rules:
        asyncio.run(_serve(release, paths, listener, rules))


@pytest.mark.round(
    "a real uv sync supplies an editable package to the desktop service, a real worker computes with it, "
    "and a saved edit restarts the backend while keeping the existing browser session",
)
def test_desktop_project_backend_runs_its_package_and_keeps_the_open_window_through_reload(tmp_path, studio_root):
    """Caught: a packaged window uses bundled declarations, or an editable package save disconnects the window."""
    folder = environment_project(tmp_path / "repository")
    paths = AppPaths.resolve(instance_root=studio_root)
    release = SimpleNamespace(contents=Path(sys.executable).resolve().parent.parent, digest="fixture")
    (studio_root / "studio").mkdir()
    (studio_root / "studio/index.html").write_text("<!doctype html>")
    (studio_root / "dependencies").write_text("{}")
    command = (
        "import sys; from pathlib import Path; "
        "from tests.test_desktop_environment_open import _serve_fixture; "
        "_serve_fixture(Path(sys.argv[1]), Path(sys.argv[2]))"
    )
    log_path = tmp_path / "service.log"
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    host = HostClient(paths.host, interpreter=None)

    def health():
        try:
            return call(paths, "health", timeout=HANG_SECONDS)
        except (OSError, TimeoutError):
            return None

    with log_path.open("wb") as log, subprocess.Popen(
        [sys.executable, "-B", "-c", command, str(studio_root), shutil.which("uv")],
        env=os.environ | {OWNER_ENV: str(os.getpid())}, stdout=log, stderr=log,
    ) as service:
        try:
            wait_until(lambda: health() or service.poll() is not None)
            assert service.poll() is None, log_path.read_text()
            ticket = connect(release, paths, seconds=1, action="ticket", disposition="defer", project_folder=str(folder))
            assert ticket["status"] == "ready", (ticket, log_path.read_text())
            origin = ticket["origin"]
            assert origin != health()["origin"]
            _, token = urldefrag(ticket["url"])
            assert ticket["url"].startswith(f"{origin}/")
            exchange = Request(f"{origin}/_desktop/exchange", method="POST",
                               headers={"Origin": origin, "X-Feedbax-Ticket": token})
            with client.open(exchange, timeout=HANG_SECONDS) as response:
                project_id = response.headers["X-Feedbax-Project"]
            project = f"{origin}/api/projects/{project_id}"

            def get(path):
                with client.open(path, timeout=HANG_SECONDS) as response:
                    return json.load(response)

            def window():
                revision = get(project)["revision"]
                return revision, get(f"{project}/train-runs?revision={revision}&window_map=true")["window_map"]

            revision, plan = window()
            assert plan["problems"] == []
            run = json.dumps({
                "revision": revision, "token": "desktop-environment",
                "run_keys": [row["key"] for row in plan["rows"]],
            }).encode()
            with client.open(Request(
                f"{project}/train-runs", data=run, headers={"Origin": origin, "content-type": "application/json"},
            ), timeout=HANG_SECONDS) as response:
                assert response.status == 202
            jobs = wait_until(lambda: (rows := host.jobs(project=project_id)) and all(row["outcome"] for row in rows) and rows)
            assert {row["state"] for row in jobs} == {"succeeded"}, jobs
            assert {Path(row["data"]["runtime"]) for row in jobs} == {folder.parent / ".venv/bin/python"}
            host_pid = host.ping()["pid"]

            source = folder.parent / PACKAGE_SOURCE / "__init__.py"
            original = source.read_text()
            extra = original[original.index("@operation"):original.index("class Readout")].replace("def speed(", "def speed_again(")
            source.write_text(original + "\n\n" + extra)
            (folder / "steps/again.json").write_text(json.dumps(analysis_step(f"{OPERATION}_again", "rollout")))

            def updated():
                try:
                    _, plan = window()
                except (URLError, OSError):
                    return None
                return (
                    any(row["key"]["step"] == "again" for row in plan["rows"])
                    and not any(problem["step"] == "again" for problem in plan["problems"])
                )

            wait_until(updated)
            assert host.ping()["pid"] == host_pid
        finally:
            if service.poll() is None:
                service.terminate()
                service.wait(timeout=HANG_SECONDS)
            host.shutdown()
