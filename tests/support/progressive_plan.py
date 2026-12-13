"""Builders shared by the tests of progressive plan."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from feedbax.home import WEB_DATA_VARIABLE
from feedbax.project_location import ProjectFolderLocation
from feedbax.web.app import create_app


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def open_in_place(tmp_path: Path, folder: Path):
    location = ProjectFolderLocation.selected(folder)
    return create_app(projects_dir=tmp_path / "projects", recorded_folders=lambda: (location,), automatic_run="off")


def project_id(client: TestClient) -> str:
    (location,) = client.app.state.project_folders.locations._recorded()
    return location.project_id


def project_url(client: TestClient) -> str:
    return f"/api/projects/{project_id(client)}"


def answered(response):
    assert response.status_code == 200, response.text
    return response.json()
