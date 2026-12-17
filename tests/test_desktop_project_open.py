"""Exercise native project tickets through the private and browser transports."""

from base64 import b64encode
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.project_io import STUDIO_WRITE_LOCK_FILENAME, read_text_project_snapshot
from feedbax.contracts.studio_project import StudioProjectRename
from feedbax import project_folder
from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.preferences import register_preferences
from feedbax.jobs import PlanJobAttempts
from feedbax.web.app import create_app
from tests.support.checked_runs import whole_train_runs
from tests.support.commands import command
from tests.support.hang import HANG_SECONDS
from tests.support.desktop_project_open import desktop_clients, ticket_result, write_train
from tests.support.project_files import changing


@pytest.fixture
def served():
    """Run a Studio app's startup, as the desktop backend serves it, and stop it when the test ends."""
    with ExitStack() as stack:
        def started(app):
            stack.enter_context(TestClient(app))
            return app
        yield started


def test_native_entry_opens_start_and_project_windows(tmp_path, monkeypatch, served):
    projects = tmp_path / "projects"
    app = served(create_app(projects_dir=projects))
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

    transport, control, browser = desktop_clients(app)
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
        assert ticket_result(refused, state="refused")["fault"] == fault
    assert control.post(ticket_url, json={
        "project_id": second.project_id,
        "project_folder": str(first_location.path),
    }).status_code == 422

    before_start = set(projects.iterdir())
    default_ticket = ticket_result(control.post(ticket_url, json={}))
    assert "project" not in default_ticket
    default = exchange(default_ticket["ticket"])
    assert default.status_code == 204
    assert default.headers["x-feedbax-start"] == "1"
    assert "x-feedbax-project" not in default.headers
    assert "x-feedbax-activity" not in default.headers
    assert "HttpOnly" in default.headers["set-cookie"]
    listed = browser.post("/api/op/listProjects", json={}, headers={"Origin": endpoint.origin})
    assert listed.status_code == 200
    assert {entry["project_id"] for entry in listed.json()["projects"]} == {first.project_id, second.project_id}
    assert set(projects.iterdir()) == before_start
    assert exchange(default_ticket["ticket"]).status_code == 422
    assert browser.post(ticket_url, json={}, headers={"Origin": endpoint.origin}).status_code == 422
    browser.cookies.clear()

    for project, location in ((first, first_location), (second, second_location)):
        open_url = f"/api/projects/{location.path.name}/op/readProjectOpened"
        browser.cookies.clear()
        assert browser.post(open_url, json={}, headers={"Origin": endpoint.origin}).status_code == 422
        ticket = ticket_result(control.post(ticket_url, json={"project_folder": str(location.path)}))
        assert ticket["project"] == {"id": project.project_id, "title": "same_title"}
        authenticated = exchange(ticket["ticket"])
        assert authenticated.status_code == 204
        assert authenticated.headers["x-feedbax-project"] == project.project_id
        assert exchange(ticket["ticket"]).status_code == 422
        opened = browser.post(open_url, json={}, headers={"Origin": endpoint.origin})
        assert opened.status_code == 200, opened.text
        assert opened.json()["snapshot"]["project_id"] == project.project_id
        assert opened.json()["configuration"]["project"] == "same_title"

    renewed_ticket = ticket_result(control.post(ticket_url, json={"project_id": first_location.path.name}))
    assert renewed_ticket["project"] == {"id": first.project_id, "title": "same_title"}
    ticket = transport.tickets[renewed_ticket["ticket"]]
    monkeypatch.setattr(desktop_transport, "time", SimpleNamespace(monotonic=lambda: ticket.expires))
    assert exchange(renewed_ticket["ticket"]).status_code == 422


def _cli_request_id(app, root: Path) -> str:
    code, out, err = command(app.state, "plan", cwd=root)
    assert code == 0, err
    address, request_id = out.split()
    assert address == "train"
    return request_id


def test_external_git_project_opens_saves_and_reopens_in_place(tmp_path, monkeypatch, served):
    projects = tmp_path / "projects"
    repo = tmp_path / "agent checkout"
    write_train(repo)
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, timeout=HANG_SECONDS)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, timeout=HANG_SECONDS)
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    app = served(create_app(projects_dir=projects))
    transport, control, browser = desktop_clients(app)
    origin = {"Origin": transport.endpoint.origin}
    ticket_url = "/_desktop/ticket"

    def select(path):
        return ticket_result(control.post(ticket_url, json={"project_folder": str(path)}))

    def exchange(ticket):
        response = browser.post(
            "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": ticket["ticket"]},
        )
        assert response.status_code == 204
        assert response.headers["x-feedbax-project"] == ticket["project"]["id"]

    def studio_request_id(project_id, revision):
        row, = whole_train_runs(SimpleNamespace(app=app), project_id, revision)["rows"]
        return row["request_id"]

    monkeypatch.setattr(
        app.state.job_service, "read_plan_attempts", lambda **_scope: PlanJobAttempts({}, host_answered=False),
    )
    local = app.state.project_folders.new("local").snapshot
    created = ticket_result(control.post(ticket_url, json={"project_id": local.project_id}))
    exchange(created)
    created_id = created["project"]["id"]
    created_path = Path(created["folder"]["path"])
    assert list(projects.iterdir()) == [created_path]
    assert browser.post(ticket_url, json={"project_folder": str(repo)}, headers=origin).status_code == 422
    assert set(browser.post("/api/projects/agent%20checkout/op/readProjectOpened", json={}, headers=origin).json()) == {"defect"}
    assert browser.post("/api/projects/external-unknown/op/readProjectOpened", json={}, headers=origin).status_code == 422
    assert browser.post(f"/api/projects/{repo}/op/readProjectOpened", json={}, headers=origin).status_code == 404

    selected = select(repo)
    project_id = selected["project"]["id"]
    assert selected["project"]["title"] == "same_title"
    assert project_id != created_id
    exchange(selected)
    url = f"/api/projects/{project_id}"
    opened = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin)
    assert opened.status_code == 200, opened.text
    revision = opened.json()["snapshot"]["revision"]
    original_request = studio_request_id(project_id, revision)
    assert original_request == _cli_request_id(app, repo)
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
    new_request = studio_request_id(project_id, new_revision)
    assert new_request != original_request
    assert new_request == _cli_request_id(app, repo)

    assert select(repo)["project"] == selected["project"]
    alternate_case = repo.with_name(repo.name.swapcase())
    if alternate_case.exists():
        assert select(alternate_case)["project"] == selected["project"]
    renewed = ticket_result(control.post(ticket_url, json={"project_id": project_id}))
    exchange(renewed)
    assert browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()["snapshot"]["revision"] == new_revision

    other = tmp_path / "other" / repo.name
    write_train(other)
    assert select(other)["project"] != selected["project"]
    assert list(projects.iterdir()) == [created_path]

    moved = repo.rename(tmp_path / "moved")
    assert select(moved)["project"] != selected["project"]
    repo.symlink_to(moved, target_is_directory=True)
    refused = control.post(ticket_url, json={"project_folder": str(repo)})
    assert ticket_result(refused, state="refused")["fault"] == "project_invalid"
    assert browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).status_code in (404, 422)
    repo.unlink()
    write_train(repo)
    assert select(repo)["project"] != selected["project"]
    assert browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).status_code == 422
    assert read_text_project_snapshot(moved).revision == new_revision


def test_external_pin_authority(tmp_path, served):
    app = served(create_app(projects_dir=tmp_path / "projects"))
    folders = app.state.project_folders
    repo = tmp_path / "agent checkout"
    write_train(repo, pinned_base=Path("pinned-train.json"))
    project_id = folders.open_native_folder(repo)[0].snapshot.project_id
    run, = folders.read_plan(project_id, revision=None).plan.runs
    assert run.request_id == _cli_request_id(app, repo)

    with changing(repo / "pinned-train.json"):
        (repo / "pinned-train.json").rename(tmp_path / "pinned-train.json")
        (repo / "pinned-train.json").symlink_to(tmp_path / "pinned-train.json")
    refused = folders.read_plan(project_id, revision=None).plan
    assert not refused.runs
    assert any("outside the authorized directory" in problem.detail for problem in refused.diagnostics)


def test_replacement_after_grant_lookup_cannot_receive_a_write(tmp_path, monkeypatch, served):
    app = served(create_app(projects_dir=tmp_path / "projects"))
    folders = app.state.project_folders
    repo = tmp_path / "selected"
    write_train(repo)
    before = folders.open_native_folder(repo)[0].snapshot
    transport, control, browser = desktop_clients(app)
    ticket = ticket_result(control.post("/_desktop/ticket", json={"project_id": before.project_id}))["ticket"]
    origin = {"Origin": transport.endpoint.origin}
    assert browser.post("/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": ticket}).status_code == 204
    moved = tmp_path / "moved"
    lookup = folders.locations.named

    def replace_after_lookup(project_id):
        grant = lookup(project_id)
        repo.rename(moved)
        write_train(repo)
        return grant

    monkeypatch.setattr(folders.locations, "named", replace_after_lookup)
    response = browser.post(
        f"/api/projects/{before.project_id}/op/renameProject",
        json={"revision": before.revision, "name": "changed"},
        headers=origin,
    )
    assert response.status_code == 422, response.text
    assert not (repo / STUDIO_WRITE_LOCK_FILENAME).exists()
    assert read_text_project_snapshot(repo).revision == read_text_project_snapshot(moved).revision == before.revision


def test_replacement_during_publish_cannot_receive_a_write(tmp_path, monkeypatch, served):
    folders = served(create_app(projects_dir=tmp_path / "projects")).state.project_folders
    repo = tmp_path / "selected"
    moved = tmp_path / "moved"
    write_train(repo)
    snapshot = folders.open_native_folder(repo)[0].snapshot
    rename = project_folder.rename_no_replace

    def replace_at_publish(source, destination, **kwargs):
        repo.rename(moved)
        write_train(repo)
        rename(source, destination, **kwargs)

    monkeypatch.setattr(project_folder, "rename_no_replace", replace_at_publish)
    with pytest.raises(project_folder.ProjectFolderInvalid, match="identity changed"):
        folders.rename(snapshot.project_id, StudioProjectRename(name="changed", revision=snapshot.revision))
    assert read_text_project_snapshot(repo).revision == snapshot.revision
    assert read_text_project_snapshot(moved).configuration.project == "changed"


def test_external_replay_restores_exact_git_bytes(tmp_path, served):
    repo = tmp_path / "external checkout"
    write_train(repo)
    app = served(create_app(projects_dir=tmp_path / "projects"))
    transport, control, browser = desktop_clients(app)
    selected = ticket_result(control.post("/_desktop/ticket", json={"project_folder": str(repo)}))
    origin = {"Origin": transport.endpoint.origin}
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": selected["ticket"]},
    ).status_code == 204
    url = f"/api/projects/{selected['project']['id']}"
    before = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()["snapshot"]
    step = repo / "steps" / "train.json"
    original = step.read_bytes()
    address = {"kind": "step", "id": "train"}
    outside = original.rstrip() + b"\n\n"
    with changing(step):
        step.write_bytes(outside)
    after = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()["snapshot"]
    assert after["revision"] != before["revision"]
    for current, target in ((outside, original), (original, outside)):
        replay = browser.post(
            f"{url}/op/replayProject", headers=origin, json={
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


def test_restore_revalidates_both_windows_after_a_service_restart(tmp_path, served):
    projects = tmp_path / "managed"
    repo = tmp_path / "outside checkout"
    write_train(repo)
    settings = tmp_path / "studio.json"

    def desktop():
        app = create_app(projects_dir=projects)
        register_preferences(app, settings)
        served(app)
        transport, control, browser = desktop_clients(app)
        return control, browser, {"Origin": transport.endpoint.origin}

    def ticket(control, **body):
        return ticket_result(control.post("/_desktop/ticket", json=body))

    def exchange(browser, origin, issued):
        result = browser.post("/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]})
        assert result.status_code == 204, result.text
        assert result.headers["x-feedbax-project"] == issued["project"]["id"]

    first_control, first_browser, first_origin = desktop()
    start = ticket(first_control)
    started = first_browser.post("/_desktop/exchange", headers={**first_origin, "X-Feedbax-Ticket": start["ticket"]})
    assert started.status_code == 204, started.text
    assert started.headers["x-feedbax-start"] == "1"
    created = first_browser.post("/api/op/newProject", json={"name": "managed_project"}, headers=first_origin)
    assert created.status_code == 200, created.text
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
        assert set(refused.json()) == {"defect"}, refused.text

    control, browser, origin = desktop()
    external_id = opened[1]["project"]["id"]
    unknown = control.post("/_desktop/ticket", json={"project_id": external_id})
    assert ticket_result(unknown, state="refused")["fault"] == "not_found"
    browser.cookies.update(first_browser.cookies)
    for project_id in expected:
        assert browser.get(f"/api/desktop/preferences/windows/{project_id}").status_code == 422
    browser.cookies.clear()
    for original in opened:
        folder = original["folder"]
        request = {"project_folder": folder["path"], "folder_inode": folder["inode"]}
        restored = ticket(control, **request)
        assert restored["project"] == original["project"]
        assert restored["folder"] == folder
        exchange(browser, origin, restored)
        project_id = restored["project"]["id"]
        route = f"/api/desktop/preferences/windows/{project_id}"
        assert browser.get(route).json() == expected[project_id]
        assert browser.post("/_desktop/ticket", json=request, headers=origin).status_code == 422

    repo.rename(tmp_path / "moved")
    write_train(repo)
    control, _, _ = desktop()
    refused = control.post("/_desktop/ticket", json={
        "project_folder": str(repo), "folder_inode": opened[1]["folder"]["inode"],
    })
    assert ticket_result(refused, state="refused")["fault"] == "not_found"
    assert not (repo / STUDIO_WRITE_LOCK_FILENAME).exists()
    unknown = control.post("/_desktop/ticket", json={"project_id": external_id})
    assert ticket_result(unknown, state="refused")["fault"] == "not_found"

def test_recent_ticket_returns_the_latest_acknowledged_title(tmp_path, served):
    projects = tmp_path / "projects"
    transport, control, browser = desktop_clients(served(create_app(projects_dir=projects)))
    origin = {"Origin": transport.endpoint.origin}
    start = ticket_result(control.post("/_desktop/ticket", json={}))
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": start["ticket"]},
    ).headers["x-feedbax-start"] == "1"
    created = browser.post("/api/op/newProject", json={"name": "first_title"}, headers=origin)
    assert created.status_code == 200, created.text
    issued = ticket_result(control.post("/_desktop/ticket", json={
        "project_id": created.json()["snapshot"]["project_id"],
    }))
    project_id = issued["project"]["id"]
    location = issued["folder"]
    assert list(projects.iterdir()) == [Path(location["path"])]
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]},
    ).status_code == 204
    url = f"/api/projects/{project_id}"
    revision = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()["snapshot"]["revision"]
    renamed = browser.post(f"{url}/op/renameProject", json={"revision": revision, "name": "renamed"}, headers=origin)
    assert renamed.status_code == 200, renamed.text
    request = {"project_folder": location["path"], "folder_inode": location["inode"]}
    assert browser.post("/_desktop/ticket", json=request, headers=origin).status_code == 422
    reopened = ticket_result(control.post("/_desktop/ticket", json=request))
    assert reopened["project"] == {"id": project_id, "title": "renamed"}
    assert reopened["folder"] == location
    assert list(projects.iterdir()) == [Path(location["path"])]


@pytest.mark.parametrize("entries", [
    {"README.txt": b"ordinary folder"},
    {"first.feedbax": b"one", "second.feedbax": b"two"},
    {"broken.feedbax": b"not a declaration"},
])
def test_native_open_refuses_without_writing_to_selected_folder(tmp_path, entries, served):
    repo = tmp_path / "checkout"
    repo.mkdir()
    for name, content in entries.items():
        (repo / name).write_bytes(content)
    _, control, _ = desktop_clients(served(create_app(projects_dir=tmp_path / "projects")))

    refused = control.post("/_desktop/ticket", json={"project_folder": str(repo)})

    assert ticket_result(refused, state="refused")["fault"] == "project_invalid"
    assert {path.name: path.read_bytes() for path in repo.iterdir()} == entries


def test_native_declaration_entry_and_rename_preserve_folder_and_plan(tmp_path, served):
    projects = tmp_path / "projects"
    repo = tmp_path / "checkout"
    write_train(repo)
    app = served(create_app(projects_dir=projects))
    transport, control, browser = desktop_clients(app)
    origin = {"Origin": transport.endpoint.origin}
    declaration = repo / "same_title.feedbax"
    path_ticket = {"project_file": str(declaration)}
    issued = ticket_result(control.post("/_desktop/ticket", json=path_ticket))
    project_id = issued["project"]["id"]
    assert browser.post(
        "/_desktop/exchange", headers={**origin, "X-Feedbax-Ticket": issued["ticket"]},
    ).status_code == 204
    assert browser.post("/_desktop/ticket", json=path_ticket, headers=origin).status_code == 422
    folder = ticket_result(control.post("/_desktop/ticket", json={"project_folder": str(repo)}))
    assert folder["project"] == issued["project"] and folder["folder"] == issued["folder"]
    url = f"/api/projects/{project_id}"
    snapshot = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()["snapshot"]
    request_id = _cli_request_id(app, repo)
    original_plan = app.state.project_folders.read_plan(project_id, revision=snapshot["revision"]).plan
    assert [run.request_id for run in original_plan.runs] == [request_id]
    raw = declaration.read_bytes()
    inode = declaration.stat().st_ino
    rename = {"revision": snapshot["revision"], "name": "Same_title"}
    saved = browser.post(f"{url}/op/renameProject", json=rename, headers=origin)
    assert saved.status_code == 200, saved.text
    renamed = repo / "Same_title.feedbax"
    assert [path.name for path in repo.glob("*.feedbax")] == [renamed.name]
    assert renamed.stat().st_ino == inode and renamed.read_bytes() == raw
    assert saved.json()["revision"] != snapshot["revision"]
    assert saved.json()["name"] == "Same_title"
    assert browser.post(f"{url}/op/renameProject", json=rename, headers=origin).status_code == 409
    refused_declaration = control.post("/_desktop/ticket", json=path_ticket)
    assert ticket_result(refused_declaration, state="refused")["fault"] == "project_invalid"
    assert _cli_request_id(app, repo) == request_id

    other = repo / "other.feedbax"
    with changing(other):
        other.write_bytes(raw)
    refused = browser.post(f"{url}/op/renameProject", json={
        "revision": saved.json()["revision"], "name": "other",
    }, headers=origin)
    assert refused.status_code == 422 and "Same_title.feedbax, other.feedbax" in refused.text
    with changing(other):
        other.unlink()
    with changing(renamed, other):
        renamed.rename(other)
    reopened = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()
    assert reopened["configuration"]["project"] == "other"
    assert reopened["snapshot"]["project_id"] == project_id
    assert _cli_request_id(app, repo) == request_id
    assert app.state.project_folders.read_plan(project_id, revision=None).plan == original_plan
    reopened_ticket = ticket_result(control.post("/_desktop/ticket", json={"project_file": str(other)}))
    assert reopened_ticket["project"] == {
        "id": project_id, "title": "other",
    }


def test_represented_declaration_uses_the_private_window_binding(tmp_path, served):
    projects = tmp_path / "projects"
    repo = projects / "checkout"
    write_train(repo)
    transport, control, browser = desktop_clients(served(create_app(projects_dir=projects)))
    origin = {"Origin": transport.endpoint.origin}
    original = repo / "same_title.feedbax"
    ticket = ticket_result(control.post("/_desktop/ticket", json={"project_file": str(original)}))
    assert Path(ticket["declaration"]) == original
    binding = {
        "project_id": ticket["project"]["id"],
        "folder_inode": ticket["folder"]["inode"],
        "generation": transport.endpoint.generation,
    }
    route = "/_desktop/op/representedDeclaration"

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
    assert browser.post(route, headers=origin, json=binding).status_code == 422
    url = f"/api/projects/{binding['project_id']}"
    current = browser.post(f"{url}/op/readProjectOpened", json={}, headers=origin).json()
    assert "declaration" not in current and str(repo) not in str(current)
    renamed = browser.post(f"{url}/op/renameProject", headers=origin, json={
        "revision": current["snapshot"]["revision"], "name": "Same_title",
    })
    assert renamed.status_code == 200, renamed.text
    case_only = repo / "Same_title.feedbax"
    assert represented() == case_only

    outside = repo / "outside.feedbax"
    with changing(case_only, outside):
        case_only.rename(outside)
    assert represented() == outside
    copied = repo / "other.feedbax"
    with changing(copied):
        copied.write_bytes(outside.read_bytes())
    assert represented() is None
    with changing(copied):
        copied.unlink()
    assert represented() == outside
    raw = outside.read_bytes()
    with changing(outside):
        outside.write_text("invalid")
    assert represented() is None
    with changing(outside):
        outside.write_bytes(raw)
    assert represented() == outside
    with changing(outside):
        outside.unlink()
    unrelated = tmp_path / "declaration.json"
    unrelated.write_bytes(raw)
    assert represented() is None
    with changing(outside):
        outside.symlink_to(unrelated)
    assert represented() is None
    with changing(outside):
        outside.unlink()
    with changing(outside):
        outside.write_bytes(raw)

    restored = ticket_result(control.post("/_desktop/ticket", json={
        "project_folder": ticket["folder"]["path"], "folder_inode": binding["folder_inode"],
    }))
    assert Path(restored["declaration"]) == outside
    repo.rename(projects / "moved")
    write_train(repo)
    assert represented() is None


@pytest.mark.real_process("A pytest process runs this file alone and must end on its own.")
def test_the_file_exits_when_run_alone():
    """Caught: a service an in-process test left open holding the interpreter at exit after the summary, which a
    run under xdist does not show."""
    subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-n", "0", "-q", "-p", "no:cacheprovider"],
        cwd=Path(__file__).parents[1], check=True, capture_output=True, timeout=HANG_SECONDS,
    )
