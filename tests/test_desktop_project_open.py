"""Exercise native project tickets through the private and browser transports."""

from base64 import b64encode
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from feedbax.cli import main
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.project import ExternalBase, InlineBase
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import (
    ProjectConfiguration,
    STUDIO_WRITE_LOCK_FILENAME,
    read_text_project_snapshot,
)
from feedbax.contracts.studio_project import StudioProjectRename
from feedbax import project_folder
from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.control import Endpoint
from feedbax.desktop.preferences import register_preferences
from feedbax.jobs import PlanJobAttempts
from feedbax.web.app import create_app
from tests.support.managed_train_fixture import managed_train_project
from tests.support.hang import HANG_SECONDS


def _desktop_clients(app):
    endpoint = Endpoint.create(41234)
    transport = desktop_transport.DesktopTransport(app, endpoint)
    transport.register_ticket_route(lambda: False)

    async def unix_socket(scope, receive, send):
        await transport({**scope, "server": None}, receive, send)

    async def loopback_socket(scope, receive, send):
        if scope["type"] == "http":
            # TestClient uses a list, while Uvicorn supplies the bound socket address.
            scope = {**scope, "server": tuple(scope["server"])}
        await transport(scope, receive, send)

    control = TestClient(unix_socket, base_url="http://localhost")
    browser = TestClient(loopback_socket, base_url=endpoint.origin)
    return transport, control, browser


def _ticket_result(response, *, state="ready"):
    assert response.status_code == 200, response.text
    terminal = json.loads(response.text.splitlines()[-1])
    assert terminal["state"] == state, terminal
    return terminal


def test_native_entry_opens_start_and_project_windows(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    app = create_app(projects_dir=projects)
    folders = app.state.project_folders
    first = folders.new("first").snapshot
    second = folders.new("second").snapshot
    first_location = folders.open_native_id(first.project_id)[1]
    second_location = folders.open_native_id(second.project_id)[1]
    for project in (first, second):
        folders.rename(
            project.project_id,
            StudioProjectRename(name="same_title", revision=project.revision),
        )
    (projects / "alias").symlink_to(first_location.path, target_is_directory=True)
    (projects / "empty").mkdir()
    external = tmp_path / "external"
    external.mkdir()

    transport, control, browser = _desktop_clients(app)
    endpoint = transport.endpoint
    ticket_url = "/_desktop/ticket"
    exchange_url = "/_desktop/exchange"

    def exchange(token):
        return browser.post(
            exchange_url,
            headers={"Origin": endpoint.origin, "X-Feedbax-Ticket": token},
        )

    for path, fault in (
        (Path(first.project_id), "project_invalid"),
        (projects, "project_invalid"),
        (external, "project_invalid"),
        (projects / "alias", "project_invalid"),
        (projects / "empty", "project_invalid"),
        (projects / "missing", "not_found"),
    ):
        refused = control.post(ticket_url, json={"project_folder": str(path)})
        assert _ticket_result(refused, state="refused")["fault"] == fault
    assert control.post(ticket_url, json={
        "project_id": second.project_id,
        "project_folder": str(first_location.path),
    }).status_code == 422

    before_start = set(projects.iterdir())
    default_ticket = _ticket_result(control.post(ticket_url, json={}))
    assert "project" not in default_ticket
    default = exchange(default_ticket["ticket"])
    assert default.status_code == 204
    assert default.headers["x-feedbax-start"] == "1"
    assert "x-feedbax-project" not in default.headers
    assert "x-feedbax-activity" not in default.headers
    assert "HttpOnly" in default.headers["set-cookie"]
    listed = browser.get("/api/projects")
    assert listed.status_code == 200
    assert {entry["project_id"] for entry in listed.json()["projects"]} == {first.project_id, second.project_id}
    assert set(projects.iterdir()) == before_start
    assert exchange(default_ticket["ticket"]).status_code == 403
    assert browser.post(ticket_url, json={}, headers={"Origin": endpoint.origin}).status_code == 403
    browser.cookies.clear()

    for project, location in ((first, first_location), (second, second_location)):
        open_url = f"/api/projects/{location.path.name}/open"
        browser.cookies.clear()
        assert browser.get(open_url).status_code == 403
        ticket = _ticket_result(control.post(ticket_url, json={"project_folder": str(location.path)}))
        assert ticket["project"] == {"id": project.project_id, "title": "same_title"}
        authenticated = exchange(ticket["ticket"])
        assert authenticated.status_code == 204
        assert authenticated.headers["x-feedbax-project"] == project.project_id
        assert exchange(ticket["ticket"]).status_code == 403
        opened = browser.get(open_url)
        assert opened.status_code == 200, opened.text
        assert opened.json()["snapshot"]["project_id"] == project.project_id
        assert opened.json()["configuration"]["project"] == "same_title"

    renewed_ticket = _ticket_result(control.post(ticket_url, json={"project_id": first_location.path.name}))
    assert renewed_ticket["project"] == {"id": first.project_id, "title": "same_title"}
    ticket = transport.tickets[renewed_ticket["ticket"]]
    monkeypatch.setattr(desktop_transport, "time", SimpleNamespace(monotonic=lambda: ticket.expires))
    assert exchange(renewed_ticket["ticket"]).status_code == 403


def _write_train(root: Path, *, pinned_base: Path | None = None):
    root.mkdir(parents=True)
    project = managed_train_project()
    if pinned_base is not None:
        base = project.steps["train"].base
        assert isinstance(base, InlineBase)
        raw = base.model_dump_json(include={"inline"}).encode()
        path = root / pinned_base
        path.write_bytes(raw)
        project.steps["train"].base = ExternalBase(path=str(pinned_base), sha256=sha256_bytes(raw), pointer="/inline")
    files = dump_text_project(project, ProjectConfiguration(project="same_title", store="local-results"))
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)


def _cli_request_id(root: Path) -> str:
    out, err = StringIO(), StringIO()
    with chdir(root), redirect_stdout(out), redirect_stderr(err):
        code = main(["plan"])
    assert code == 0, err.getvalue()
    address, request_id = out.getvalue().split()
    assert address == "train"
    return request_id


def test_external_git_project_opens_saves_and_reopens_in_place(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    repo = tmp_path / "agent checkout"
    _write_train(repo)
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, timeout=HANG_SECONDS)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, timeout=HANG_SECONDS)
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    app = create_app(projects_dir=projects)
    transport, control, browser = _desktop_clients(app)
    origin = {"Origin": transport.endpoint.origin}
    ticket_url = "/_desktop/ticket"

    def select(path):
        return _ticket_result(control.post(ticket_url, json={"project_folder": str(path)}))

    def exchange(ticket):
        response = browser.post(
            "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": ticket["ticket"]},
        )
        assert response.status_code == 204
        assert response.headers["x-feedbax-project"] == ticket["project"]["id"]

    def studio_request_id(url, revision):
        response = browser.get(f"{url}/train-runs", params={"revision": revision})
        assert response.status_code == 200, response.text
        row, = response.json()["rows"]
        return row["request_id"]

    with browser:
        monkeypatch.setattr(
            app.state.job_service, "read_plan_attempts", lambda **_scope: PlanJobAttempts(0, {}, host_answered=False),
        )
        local = app.state.project_folders.new("local").snapshot
        created = _ticket_result(control.post(ticket_url, json={"project_id": local.project_id}))
        exchange(created)
        created_id = created["project"]["id"]
        created_path = Path(created["folder"]["path"])
        assert list(projects.iterdir()) == [created_path]
        assert browser.post(ticket_url, json={"project_folder": str(repo)}, headers=origin).status_code == 403
        assert browser.get("/api/projects/agent%20checkout/open").status_code == 422
        assert browser.get("/api/projects/external-unknown/open").status_code == 404
        assert browser.get(f"/api/projects/{repo}/open").status_code == 404

        selected = select(repo)
        project_id = selected["project"]["id"]
        assert selected["project"]["title"] == "same_title"
        assert project_id != created_id
        exchange(selected)
        url = f"/api/projects/{project_id}"
        opened = browser.get(f"{url}/open")
        assert opened.status_code == 200, opened.text
        revision = opened.json()["snapshot"]["revision"]
        original_request = studio_request_id(url, revision)
        assert original_request == _cli_request_id(repo)
        settled = app.state.project_folders.read_plan(project_id, revision=revision)
        assert settled.store_path == repo.resolve() / "local-results"
        assert not settled.store_path.exists()

        patch = {
            "revision": revision,
            "address": {"kind": "step", "id": "train"},
            "patches": [{"op": "replace", "path": "/base/inline/training_config/batch_size", "value": 6}],
        }
        saved = browser.patch(url, json=patch, headers=origin)
        assert saved.status_code == 200, saved.text
        new_revision = saved.json()["revision"]
        assert new_revision != revision
        assert browser.patch(url, json=patch, headers=origin).status_code == 409
        changed_files = subprocess.run(
            ["git", "diff", "--name-only"], cwd=repo, check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert changed_files.stdout.splitlines() == ["steps/train.json"]
        assert read_text_project_snapshot(repo).revision == new_revision
        new_request = studio_request_id(url, new_revision)
        assert new_request != original_request
        assert new_request == _cli_request_id(repo)

        assert select(repo)["project"] == selected["project"]
        alternate_case = repo.with_name(repo.name.swapcase())
        if alternate_case.exists():
            assert select(alternate_case)["project"] == selected["project"]
        renewed = _ticket_result(control.post(ticket_url, json={"project_id": project_id}))
        exchange(renewed)
        assert browser.get(f"{url}/open").json()["snapshot"]["revision"] == new_revision

        other = tmp_path / "other" / repo.name
        _write_train(other)
        assert select(other)["project"] != selected["project"]
        assert list(projects.iterdir()) == [created_path]

        moved = repo.rename(tmp_path / "moved")
        assert select(moved)["project"] != selected["project"]
        repo.symlink_to(moved, target_is_directory=True)
        refused = control.post(ticket_url, json={"project_folder": str(repo)})
        assert _ticket_result(refused, state="refused")["fault"] == "project_invalid"
        assert browser.get(f"{url}/open").status_code in (404, 422)
        repo.unlink()
        _write_train(repo)
        assert select(repo)["project"] != selected["project"]
        assert browser.get(f"{url}/open").status_code == 404
        assert read_text_project_snapshot(moved).revision == new_revision


def test_external_pin_authority(tmp_path):
    app = create_app(projects_dir=tmp_path / "projects")
    folders = app.state.project_folders
    repo = tmp_path / "agent checkout"
    _write_train(repo, pinned_base=Path("pinned-train.json"))
    project_id = folders.open_selected_folder(repo).snapshot.project_id
    run, = folders.read_plan(project_id, revision=None).plan.runs
    assert run.request_id == _cli_request_id(repo)

    (repo / "pinned-train.json").rename(tmp_path / "pinned-train.json")
    (repo / "pinned-train.json").symlink_to(tmp_path / "pinned-train.json")
    refused = folders.read_plan(project_id, revision=None).plan
    assert not refused.runs
    assert any("outside the authorized directory" in problem.detail for problem in refused.diagnostics)


def test_replacement_after_grant_lookup_cannot_receive_a_write(tmp_path, monkeypatch):
    app = create_app(projects_dir=tmp_path / "projects")
    folders = app.state.project_folders
    repo = tmp_path / "selected"
    _write_train(repo)
    before = folders.open_selected_folder(repo).snapshot
    transport, control, browser = _desktop_clients(app)
    ticket = _ticket_result(control.post("/_desktop/ticket", json={"project_id": before.project_id}))["ticket"]
    origin = {"Origin": transport.endpoint.origin}
    assert browser.post("/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": ticket}).status_code == 204
    moved = tmp_path / "moved"
    lookup = folders._folder

    def replace_after_lookup(project_id):
        grant = lookup(project_id)
        repo.rename(moved)
        _write_train(repo)
        return grant

    monkeypatch.setattr(folders, "_folder", replace_after_lookup)
    response = browser.post(
        f"/api/projects/{before.project_id}/rename",
        json={"revision": before.revision, "name": "changed"},
        headers=origin,
    )
    assert response.status_code == 404, response.text
    assert not (repo / STUDIO_WRITE_LOCK_FILENAME).exists()
    assert read_text_project_snapshot(repo).revision == read_text_project_snapshot(moved).revision == before.revision


def test_replacement_during_publish_cannot_receive_a_write(tmp_path, monkeypatch):
    folders = create_app(projects_dir=tmp_path / "projects").state.project_folders
    repo = tmp_path / "selected"
    moved = tmp_path / "moved"
    _write_train(repo)
    snapshot = folders.open_selected_folder(repo).snapshot
    rename = project_folder.rename_no_replace

    def replace_at_publish(source, destination, **kwargs):
        repo.rename(moved)
        _write_train(repo)
        rename(source, destination, **kwargs)

    monkeypatch.setattr(project_folder, "rename_no_replace", replace_at_publish)
    with pytest.raises(project_folder.ProjectFolderInvalid, match="identity changed"):
        folders.rename(snapshot.project_id, StudioProjectRename(name="changed", revision=snapshot.revision))
    assert read_text_project_snapshot(repo).revision == snapshot.revision
    assert read_text_project_snapshot(moved).configuration.project == "changed"


def test_external_replay_restores_exact_git_bytes(tmp_path):
    repo = tmp_path / "external checkout"
    _write_train(repo)
    app = create_app(projects_dir=tmp_path / "projects")
    transport, control, browser = _desktop_clients(app)
    selected = _ticket_result(control.post("/_desktop/ticket", json={"project_folder": str(repo)}))
    origin = {"Origin": transport.endpoint.origin}
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": selected["ticket"]},
    ).status_code == 204
    url = f"/api/projects/{selected['project']['id']}"
    before = browser.get(f"{url}/open").json()["snapshot"]
    step = repo / "steps" / "train.json"
    original = step.read_bytes()
    address = {"kind": "step", "id": "train"}
    outside = original.rstrip() + b"\n\n"
    step.write_bytes(outside)
    after = browser.get(f"{url}/open").json()["snapshot"]
    assert after["revision"] != before["revision"]
    for current, target in ((outside, original), (original, outside)):
        replay = browser.post(
            f"{url}/history/replay", headers=origin, json={
                "revision": after["revision"],
                "files": [{
                    "address": address, "before": sha256_bytes(current),
                    "after": b64encode(target).decode("ascii"),
                }],
            },
        )
        assert replay.status_code == 200, replay.text
        assert step.read_bytes() == target
        after = replay.json()


def test_restore_revalidates_both_windows_after_a_service_restart(tmp_path):
    projects = tmp_path / "managed"
    repo = tmp_path / "outside checkout"
    _write_train(repo)
    settings = tmp_path / "studio.json"

    def desktop():
        app = create_app(projects_dir=projects)
        register_preferences(app, settings)
        transport, control, browser = _desktop_clients(app)
        return control, browser, {"Origin": transport.endpoint.origin}

    def ticket(control, **body):
        return _ticket_result(control.post("/_desktop/ticket", json=body))

    def exchange(browser, origin, issued):
        result = browser.post("/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]})
        assert result.status_code == 204, result.text
        assert result.headers["x-feedbax-project"] == issued["project"]["id"]

    first_control, first_browser, first_origin = desktop()
    start = ticket(first_control)
    started = first_browser.post("/_desktop/exchange", headers={**first_origin, "X-Feedbax-Ticket": start["ticket"]})
    assert started.status_code == 204, started.text
    assert started.headers["x-feedbax-start"] == "1"
    created = first_browser.post("/api/projects", json={"name": "managed_project"}, headers=first_origin)
    assert created.status_code == 201, created.text
    managed_id = created.json()["snapshot"]["project_id"]
    opened = [ticket(first_control, project_id=managed_id), ticket(first_control, project_folder=str(repo))]
    arrangement = {
        "mode": "details", "primaryView": "model", "secondaryView": "scene",
        "mapDrawerOpen": False, "detailsDrawerOpen": True, "inspectorOpen": False,
        "mapHeight": 390, "mapDrawerWidth": 264, "detailsDrawerWidth": 220, "inspectorWidth": 244,
        "secondaryWidth": 440, "modelPaths": {"primary": {"document": "point-mass", "path": ["nested"]}},
        "sections": {"runs.inputs": False}, "sectionShares": {"scene.outline": 0.4}, "pins": {"secondary": {"stepId": "train"}},
        "stepId": "train", "focus": {"stepId": "train", "runId": "run-1"},
        "clock": {"seed": 3, "count": 8, "shelf": {"task": True}, "trails": False, "mean": {"by": None, "align": None}},
        "sceneAxes": False, "timeUnit": "steps",
    }
    expected = {}
    for index, issued in enumerate(opened):
        exchange(first_browser, first_origin, issued)
        project_id = issued["project"]["id"]
        route = f"/api/desktop/preferences/windows/{project_id}"
        expected[project_id] = {**arrangement, "mapHeight": 390 + index * 100}
        saved = first_browser.put(route, json=expected[project_id], headers=first_origin)
        assert saved.status_code == 204, saved.text
        refused = first_browser.put(
            route, json={**expected[project_id], "project_folder": str(repo)}, headers=first_origin,
        )
        assert refused.status_code == 422, refused.text

    control, browser, origin = desktop()
    external_id = opened[1]["project"]["id"]
    unknown = control.post("/_desktop/ticket", json={"project_id": external_id})
    assert _ticket_result(unknown, state="refused")["fault"] == "not_found"
    browser.cookies.update(first_browser.cookies)
    for project_id in expected:
        assert browser.get(f"/api/desktop/preferences/windows/{project_id}").status_code == 403
    browser.cookies.clear()
    for original in opened:
        folder = original["folder"]
        request = {"project_folder": folder["path"], "folder_identity": folder["identity"]}
        restored = ticket(control, **request)
        assert restored["project"] == original["project"]
        assert restored["folder"] == folder
        exchange(browser, origin, restored)
        project_id = restored["project"]["id"]
        route = f"/api/desktop/preferences/windows/{project_id}"
        assert browser.get(route).json() == expected[project_id]
        assert browser.post("/_desktop/ticket", json=request, headers=origin).status_code == 403

    repo.rename(tmp_path / "moved")
    _write_train(repo)
    control, _, _ = desktop()
    refused = control.post("/_desktop/ticket", json={
        "project_folder": str(repo), "folder_identity": opened[1]["folder"]["identity"],
    })
    assert _ticket_result(refused, state="refused")["fault"] == "not_found"
    assert not (repo / STUDIO_WRITE_LOCK_FILENAME).exists()
    unknown = control.post("/_desktop/ticket", json={"project_id": external_id})
    assert _ticket_result(unknown, state="refused")["fault"] == "not_found"

def test_recent_ticket_returns_the_latest_acknowledged_title(tmp_path):
    projects = tmp_path / "projects"
    transport, control, browser = _desktop_clients(create_app(projects_dir=projects))
    origin = {"Origin": transport.endpoint.origin}
    start = _ticket_result(control.post("/_desktop/ticket", json={}))
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": start["ticket"]},
    ).headers["x-feedbax-start"] == "1"
    created = browser.post("/api/projects", json={"name": "first_title"}, headers=origin)
    assert created.status_code == 201, created.text
    issued = _ticket_result(control.post("/_desktop/ticket", json={
        "project_id": created.json()["snapshot"]["project_id"],
    }))
    project_id = issued["project"]["id"]
    location = issued["folder"]
    assert list(projects.iterdir()) == [Path(location["path"])]
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]},
    ).status_code == 204
    url = f"/api/projects/{project_id}"
    revision = browser.get(f"{url}/open").json()["snapshot"]["revision"]
    renamed = browser.post(f"{url}/rename", json={"revision": revision, "name": "renamed"}, headers=origin)
    assert renamed.status_code == 200, renamed.text
    request = {"project_folder": location["path"], "folder_identity": location["identity"]}
    assert browser.post("/_desktop/ticket", json=request, headers=origin).status_code == 403
    reopened = _ticket_result(control.post("/_desktop/ticket", json=request))
    assert reopened["project"] == {"id": project_id, "title": "renamed"}
    assert reopened["folder"] == location
    assert list(projects.iterdir()) == [Path(location["path"])]


@pytest.mark.parametrize("entries", [
    {"README.txt": b"ordinary folder"},
    {"first.feedbax": b"one", "second.feedbax": b"two"},
    {"broken.feedbax": b"not a declaration"},
])
def test_native_open_refuses_without_writing_to_selected_folder(tmp_path, entries):
    repo = tmp_path / "checkout"
    repo.mkdir()
    for name, content in entries.items():
        (repo / name).write_bytes(content)
    _, control, _ = _desktop_clients(create_app(projects_dir=tmp_path / "projects"))

    refused = control.post("/_desktop/ticket", json={"project_folder": str(repo)})

    assert _ticket_result(refused, state="refused")["fault"] == "project_invalid"
    assert {path.name: path.read_bytes() for path in repo.iterdir()} == entries


def test_native_declaration_entry_and_rename_preserve_folder_and_plan(tmp_path):
    projects = tmp_path / "projects"
    repo = tmp_path / "checkout"
    _write_train(repo)
    app = create_app(projects_dir=projects)
    transport, control, browser = _desktop_clients(app)
    origin = {"Origin": transport.endpoint.origin}
    declaration = repo / "same_title.feedbax"
    path_ticket = {"project_file": str(declaration)}
    issued = _ticket_result(control.post("/_desktop/ticket", json=path_ticket))
    project_id = issued["project"]["id"]
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]},
    ).status_code == 204
    assert browser.post("/_desktop/ticket", json=path_ticket, headers=origin).status_code == 403
    folder = _ticket_result(control.post("/_desktop/ticket", json={"project_folder": str(repo)}))
    assert folder["project"] == issued["project"] and folder["folder"] == issued["folder"]
    url = f"/api/projects/{project_id}"
    snapshot = browser.get(f"{url}/open").json()["snapshot"]
    request_id = _cli_request_id(repo)
    original_plan = app.state.project_folders.read_plan(project_id, revision=snapshot["revision"]).plan
    assert [run.request_id for run in original_plan.runs] == [request_id]
    raw = declaration.read_bytes()
    inode = declaration.stat().st_ino
    rename = {"revision": snapshot["revision"], "name": "Same_title"}
    saved = browser.post(f"{url}/rename", json=rename, headers=origin)
    assert saved.status_code == 200, saved.text
    renamed = repo / "Same_title.feedbax"
    assert [path.name for path in repo.glob("*.feedbax")] == [renamed.name]
    assert renamed.stat().st_ino == inode and renamed.read_bytes() == raw
    assert saved.json()["snapshot"]["semantic_root"] == snapshot["semantic_root"]
    assert saved.json()["snapshot"]["revision"] != snapshot["revision"]
    assert browser.post(f"{url}/rename", json=rename, headers=origin).status_code == 409
    refused_declaration = control.post("/_desktop/ticket", json=path_ticket)
    assert _ticket_result(refused_declaration, state="refused")["fault"] == "project_invalid"
    assert _cli_request_id(repo) == request_id

    other = repo / "other.feedbax"
    other.write_bytes(raw)
    refused = browser.post(f"{url}/rename", json={
        "revision": saved.json()["snapshot"]["revision"], "name": "other",
    }, headers=origin)
    assert refused.status_code == 422 and "Same_title.feedbax, other.feedbax" in refused.text
    other.unlink()
    renamed.rename(other)
    reopened = browser.get(f"{url}/open").json()
    assert reopened["configuration"]["project"] == "other"
    assert reopened["snapshot"]["project_id"] == project_id
    assert _cli_request_id(repo) == request_id
    assert app.state.project_folders.read_plan(project_id, revision=None).plan == original_plan
    reopened_ticket = _ticket_result(control.post("/_desktop/ticket", json={"project_file": str(other)}))
    assert reopened_ticket["project"] == {
        "id": project_id, "title": "other",
    }


def test_represented_declaration_uses_the_private_window_binding(tmp_path):
    projects = tmp_path / "projects"
    repo = projects / "checkout"
    _write_train(repo)
    transport, control, browser = _desktop_clients(create_app(projects_dir=projects))
    origin = {"Origin": transport.endpoint.origin}
    original = repo / "same_title.feedbax"
    ticket = _ticket_result(control.post("/_desktop/ticket", json={"project_file": str(original)}))
    assert Path(ticket["declaration"]) == original
    binding = {
        "project_id": ticket["project"]["id"],
        "folder_identity": ticket["folder"]["identity"],
        "generation": transport.endpoint.generation,
    }
    route = "/_desktop/represented-project"

    def represented():
        reply = control.post(route, json=binding)
        assert reply.status_code == 200, reply.text
        declaration = reply.json()["declaration"]
        return Path(declaration) if declaration is not None else None

    assert represented() == original
    assert control.post(route, json={**binding, "generation": "stale"}).status_code == 409
    authenticated = browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": ticket["ticket"]},
    )
    assert authenticated.status_code == 204 and "declaration" not in authenticated.headers
    assert browser.post(route, headers=origin, json=binding).status_code == 403
    url = f"/api/projects/{binding['project_id']}"
    current = browser.get(f"{url}/open").json()
    assert "declaration" not in current and str(repo) not in str(current)
    renamed = browser.post(f"{url}/rename", headers=origin, json={
        "revision": current["snapshot"]["revision"], "name": "Same_title",
    })
    assert renamed.status_code == 200, renamed.text
    case_only = repo / "Same_title.feedbax"
    assert represented() == case_only

    outside = repo / "outside.feedbax"
    case_only.rename(outside)
    assert represented() == outside
    copied = repo / "other.feedbax"
    copied.write_bytes(outside.read_bytes())
    assert represented() is None
    copied.unlink()
    assert represented() == outside
    raw = outside.read_bytes()
    outside.write_text("invalid")
    assert represented() is None
    outside.write_bytes(raw)
    assert represented() == outside
    outside.unlink()
    unrelated = tmp_path / "declaration.json"
    unrelated.write_bytes(raw)
    assert represented() is None
    outside.symlink_to(unrelated)
    assert represented() is None
    outside.unlink()
    outside.write_bytes(raw)

    restored = _ticket_result(control.post("/_desktop/ticket", json={
        "project_folder": ticket["folder"]["path"], "folder_identity": binding["folder_identity"],
    }))
    assert Path(restored["declaration"]) == outside
    repo.rename(projects / "moved")
    _write_train(repo)
    assert represented() is None
