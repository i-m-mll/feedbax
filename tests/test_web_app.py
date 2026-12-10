import json

from fastapi.testclient import TestClient
import pytest

from feedbax.home import HOST_ROOT_VARIABLE, TRAJECTORIES_VARIABLE, WEB_DATA_VARIABLE
from feedbax.host import HostClient
from feedbax.web.app import create_app


def test_target_catalog_reads_inventory_without_starting_the_local_host(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    connected = False

    def exchange(_host, message, *, timeout, wait, start_host):
        assert not start_host
        request = json.loads(message)
        assert request["op"] == "ping"
        assert request["include_runtime"] is True
        if not connected:
            raise FileNotFoundError()
        return {"value": {"runtime": {"backend": "cpu", "devices": ["Test CPU"]}}}

    monkeypatch.setattr(HostClient, "_exchange", exchange)
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as client:
        absent = client.get("/api/orchestration/targets")
        assert absent.status_code == 200, absent.text
        assert absent.json()["targets"][0]["profile"] == {"id": "local", "kind": "local", "label": "This Mac"}
        connected = True
        present = client.get("/api/orchestration/targets")
        assert present.status_code == 200, present.text
        assert present.json()["targets"][0]["profile"] == absent.json()["targets"][0]["profile"] | {
            "runtime": {"backend": "cpu", "devices": ["Test CPU"]},
        }


def test_a_backend_without_a_home_refuses_to_start(tmp_path, monkeypatch):
    """Nothing reaches the owner's home on behalf of a process that named none."""
    for variable in (HOST_ROOT_VARIABLE, WEB_DATA_VARIABLE, TRAJECTORIES_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "owner"))
    with pytest.raises(RuntimeError, match=WEB_DATA_VARIABLE):
        create_app()
    with pytest.raises(RuntimeError, match=HOST_ROOT_VARIABLE), TestClient(create_app(projects_dir=tmp_path)):
        pass
    assert not (tmp_path / "owner").exists()
