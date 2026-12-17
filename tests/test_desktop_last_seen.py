"""What a project's window last showed, kept for the next time the project opens."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.desktop.last_seen import register_last_seen
from feedbax.web.app import create_app
from tests.support.checked_runs import whole_plan_structure
from tests.support.desktop_project_open import write_train
from tests.support.progressive_plan import answered, open_in_place, project_url
from tests.support.progressive_plan import home  # noqa: F401 -- autouse pytest fixture
from tests.support.studio_costs import absent_host  # noqa: F401 -- autouse pytest fixture


def test_a_restarted_app_returns_each_project_its_own_last_seen_record(tmp_path):
    """Caught: after quitting Studio, the project reopens with no runs, or with another project's."""
    project, cache = tmp_path / "project", tmp_path / "cache" / "last-seen"
    write_train(project)

    def desktop(app: FastAPI) -> TestClient:
        register_last_seen(app, cache)
        return TestClient(app)

    with desktop(open_in_place(tmp_path, project)) as client:
        url = project_url(client)
        opened = answered(client.post(url + "/op/readProject", json={}))
        structure = whole_plan_structure(client, opened["project_id"], opened["revision"])
        (row,) = structure["window_map"]["rows"]
        record = {
            "seen_at": "2026-12-01T09:30:00.250000Z", "structure": structure,
            "runs": [{"key": row["key"], "status": "succeeded"}],
        }
        route = url.replace("/api/projects/", "/api/desktop/last-seen/")
        saved = client.put(route, json=record)
        assert saved.status_code == 204, saved.text

    with desktop(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        assert answered(client.get(route)) == record
        assert answered(client.get("/api/desktop/last-seen/another")) is None
