"""A project keeps its id, its window and its runs through a reboot, which renumbers every volume's device."""

from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from feedbax._private_json import write_private_json
from feedbax.contracts.base import sha256_bytes
from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.control import Endpoint
from feedbax.desktop.preferences import register_preferences
from feedbax.desktop.release import AppPaths
from feedbax.home import CACHE_VARIABLE, KEPT_PROJECT_IDS_VARIABLE
from feedbax.host import HostClient
from feedbax.host.records import AdmissionItem
from feedbax.project_environment import EnvironmentFailure, project_environment
from feedbax.web.app import create_app
from tests.support.checked_runs import whole_train_runs
from tests.support.device_number import FIRST_BOOT, Boot, boot
from tests.support.host import ended, inline_job
from tests.support.inline_host import inline_host_at
from tests.support.desktop_project_open import refusal_code, ticket_result, write_train
from tests.support.run_project_runtime import STUDIO, _fake_uv, _interpreter, uv_project

_ARRANGEMENT = {
    "mode": "details", "primaryView": "model", "secondaryView": "scene", "mapDrawerOpen": False,
    "detailsDrawerOpen": True, "inspectorOpen": False, "mapHeight": 410, "mapDrawerWidth": 264,
    "detailsDrawerWidth": 220, "inspectorWidth": 244, "secondaryWidth": 440,
}


class _Studio:
    """One boot's desktop service on the home: a new app, its window preferences, and its private and page clients."""

    def __init__(self, paths: AppPaths, host: HostClient | None = None) -> None:
        self.app = create_app(projects_dir=paths.web / "projects", host=host, automatic_run="off")
        register_preferences(self.app, paths.settings / "studio.json")
        transport = desktop_transport.DesktopTransport(self.app, Endpoint.create(41234))
        transport.register_ticket_route(lambda: False)

        async def unix_socket(scope, receive, send):
            await transport({**scope, "server": None}, receive, send)

        async def loopback_socket(scope, receive, send):
            await transport({**scope, "server": tuple(scope["server"])}, receive, send)

        self.control = TestClient(unix_socket, base_url="http://localhost")
        self.browser = TestClient(loopback_socket, base_url=transport.endpoint.origin)
        self.origin = {"Origin": transport.endpoint.origin}
        self.control.__enter__()

    def open(self, **request) -> dict:
        """The window the private ticket opens, its page signed in."""
        issued = ticket_result(self.control.post("/_desktop/ticket", json=request))
        exchanged = self.browser.post(
            "/_desktop/exchange", headers={**self.origin, "X-Feedbax-Ticket": issued["ticket"]},
        )
        assert exchanged.status_code == 204, exchanged.text
        return issued

    def refusal(self, **request) -> str:
        return refusal_code(self.control.post("/_desktop/ticket", json=request))

    def arrangement(self, project_id: str) -> dict | None:
        return self.browser.get(f"/api/desktop/preferences/windows/{project_id}").json()

    def runs(self, project_id: str, revision: str | None = None) -> list[dict]:
        return whole_train_runs(SimpleNamespace(app=self.app), project_id, revision)["rows"]

    def close(self) -> None:
        """End the app as its process ends, which keeps its compile work for the next."""
        self.control.__exit__(None, None, None)


def _home(tmp_path: Path, monkeypatch) -> AppPaths:
    paths = AppPaths.resolve(instance_root=tmp_path / "home")
    paths.settings.mkdir(parents=True)
    monkeypatch.setenv(KEPT_PROJECT_IDS_VARIABLE, str(paths.settings / "studio-projects.json"))
    monkeypatch.setenv(CACHE_VARIABLE, str(paths.cache))
    return paths


def _recorded_devices(paths: AppPaths, booted: Boot, *records: Path) -> list[str]:
    """Each place in the home's JSON files, the given records and the Host database's text that holds the first
    boot's device number."""
    device = str(FIRST_BOOT)
    found = [
        str(path) for path in (*paths.state.rglob("*.json"), *paths.cache.rglob("*.json"), *records)
        if device in path.read_text(errors="replace")
    ]
    for database in paths.state.rglob("*.sqlite3"):
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            for (table,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                columns = [row[1] for row in connection.execute(f"PRAGMA table_info('{table}')")]
                for column in columns:
                    if connection.execute(
                        f"SELECT 1 FROM '{table}' WHERE CAST(\"{column}\" AS TEXT) LIKE ? LIMIT 1", (f"%{device}%",),
                    ).fetchone():
                        found.append(f"{database.name}:{table}.{column}")
    assert booted.device != FIRST_BOOT
    return found


@pytest.mark.real_process("Preparing the project's environment runs uv and its interpreter as real processes.")
def test_a_project_keeps_its_id_window_and_compile_through_a_reboot(tmp_path, tmp_path_factory, monkeypatch):
    """Caught: a saved window refused as moved after a reboot, because the folder's recorded identity and the id
    derived from it held the volume's device number, which macOS assigns at each boot."""
    booted = boot(monkeypatch, tmp_path)
    paths = _home(tmp_path, monkeypatch)
    repo = tmp_path / "checkout"
    write_train(repo)
    environment = uv_project(tmp_path / "environment")
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", _interpreter(environment.parent / ".venv"), calls=calls) / "uv"
    assert not isinstance(
        project_environment(environment, uv=str(uv), feedbax=STUDIO, store=tmp_path_factory.mktemp("bytecode"), preparing=lambda: None), EnvironmentFailure,
    )

    before = _Studio(paths)
    opened = before.open(project_folder=str(repo))
    project_id = opened["project"]["id"]
    saved = before.browser.put(f"/api/desktop/preferences/windows/{project_id}", json=_ARRANGEMENT, headers=before.origin)
    assert saved.status_code == 204, saved.text
    assert before.runs(project_id)
    before.close()

    booted.reboot()
    after = _Studio(paths)
    restored = after.open(project_folder=opened["folder"]["path"], folder_inode=opened["folder"]["inode"])
    assert restored["project"] == opened["project"] and restored["folder"] == opened["folder"]
    assert after.arrangement(project_id) == _ARRANGEMENT
    after.close()
    assert _recorded_devices(paths, booted, environment.parent / ".venv" / ".feedbax-studio-sync.json") == []

    moved = repo.rename(tmp_path / "moved")
    write_train(repo)
    assert after.refusal(project_folder=str(repo), folder_inode=opened["folder"]["inode"]) == "project_folder_replaced"
    assert after.open(project_folder=str(moved))["project"]["id"] != project_id


def test_a_kept_id_names_the_folder_and_its_earlier_submissions_after_a_reboot(tmp_path, monkeypatch):
    """Caught: after a reboot Studio named a project by a new id, so the runs admitted under its earlier id, some still
    running on a machine, were no longer listed for it. A submission that made a job is kept through the Host's
    restart; one that made none leaves at it."""
    booted = boot(monkeypatch, tmp_path)
    paths = _home(tmp_path, monkeypatch)
    repo = tmp_path / "checkout"
    write_train(repo)
    kept = f"external-{sha256_bytes(b'an id recorded before this home kept ids')}"
    write_private_json(
        paths.settings / "studio-projects.json", [{"id": kept, "path": str(repo.resolve()), "inode": repo.stat().st_ino}],
    )

    with inline_host_at(paths.host) as host:
        before = _Studio(paths, HostClient(paths.host, interpreter=None))
        opened = before.open(project_folder=str(repo))
        assert opened["project"]["id"] == kept
        record = {"project": kept, "continues": None, "runs": {}}
        host.admit("before-the-reboot", [AdmissionItem("made", inline_job("made", "pass", project=kept))], record=record)
        host.admit("no-job", [], record=record)
        ended(host, inline_job("made", "pass").id)
        before.close()

    booted.reboot()
    with inline_host_at(paths.host):
        after_host = HostClient(paths.host, interpreter=None)
        after = _Studio(paths, after_host)
        restored = after.open(project_folder=opened["folder"]["path"], folder_inode=opened["folder"]["inode"])
        assert restored["project"]["id"] == kept
        assert [submission["token"] for submission in after_host.submissions(token="before-the-reboot")] == ["before-the-reboot"]
        assert after_host.submissions(token="no-job") == []
        after.close()
    assert _recorded_devices(paths, booted) == []
