"""Builders shared by the tests of desktop project open."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.project import ExternalBase, InlineBase
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.control import Endpoint, ticket_refused
from tests.support.application_registry import application_regions
from tests.support.managed_train_fixture import managed_train_project


def desktop_clients(app):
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


def ticket_result(response, *, state="ready"):
    assert response.status_code == 200, response.text
    terminal = json.loads(response.text.splitlines()[-1])
    assert terminal["state"] == state, terminal
    return terminal


def refusal_code(response) -> str:
    """The code of the refusal a ticket stream ends with, whether the line states it as its fault or as ``refused``."""
    (refusal,) = ticket_refused(ticket_result(response, state="refused")).refusals
    return refusal.code


def write_train(root: Path, *, pinned_base: Path | None = None):
    root.mkdir(parents=True)
    project = managed_train_project()
    if pinned_base is not None:
        base = project.steps["train"].base
        assert isinstance(base, InlineBase)
        raw = base.model_dump_json(include={"inline"}).encode()
        path = root / pinned_base
        path.write_bytes(raw)
        project.steps["train"].base = ExternalBase(path=str(pinned_base), sha256=sha256_bytes(raw), pointer="/inline")
    files = dump_text_project(project, ProjectConfiguration(project="same_title", store="local-results"), registries=application_regions())
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
