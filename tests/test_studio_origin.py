import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from feedbax.web import serve

FRONTEND = 3108
BACKEND = "http://127.0.0.1:8108"
STUDIO_PAGE = f"http://localhost:{FRONTEND}"

probe = FastAPI()


@probe.post("/api/write")
async def write() -> dict[str, bool]:
    return {"written": True}


@probe.websocket("/ws/events")
async def events(socket: WebSocket) -> None:
    await socket.accept()
    await socket.send_text("event")
    await socket.close()


@pytest.fixture
def client(monkeypatch) -> TestClient:
    """The application as the launcher serves it, with this module's probe in place of Studio's."""
    monkeypatch.setenv(serve.APP_VARIABLE, f"{__name__}:probe")
    monkeypatch.setenv(serve.FRONTEND_VARIABLE, str(FRONTEND))
    monkeypatch.delenv(serve.OWNER_VARIABLE, raising=False)
    return TestClient(serve.served_app(), base_url=BACKEND)


def test_studio_pages_reach_every_route_through_the_proxy(client):
    assert client.post("/api/write", headers={"Origin": STUDIO_PAGE}).json() == {"written": True}
    assert client.post("/api/write").json() == {"written": True}
    with client.websocket_connect(
        "/ws/events", headers={"Host": f"localhost:{FRONTEND}", "Origin": STUDIO_PAGE},
    ) as socket:
        assert socket.receive_text() == "event"


def test_a_rebound_name_reaches_no_route(client):
    assert client.post("/api/write", headers={"Host": "attacker.example:8108"}).status_code == 403
    assert client.post("/api/write", headers={"Host": "localhost.attacker.example"}).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/events", headers={"Host": "attacker.example:8108", "Origin": "http://attacker.example:8108"},
        ):
            pytest.fail("A rebound page opened a WebSocket")


@pytest.mark.parametrize("origin", ["http://attacker.example", "http://localhost:5173", "null"])
def test_a_page_of_another_origin_reaches_no_route(client, origin):
    assert client.post("/api/write", headers={"Origin": origin}).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/events", headers={"Origin": origin}):
            pytest.fail(f"A page of {origin} opened a WebSocket")
