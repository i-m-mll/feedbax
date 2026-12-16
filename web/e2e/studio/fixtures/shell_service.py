"""Stand in for the Service of a built desktop fixture, so that the fixture's shell opens a window onto a test Studio.

``python -m web.e2e.studio.fixtures.shell_service --socket S --release R --contents C --control T`` listens on the
fixture's Service socket ``S``. It answers ``health`` as the Service of the release ``R`` installed at ``C`` does, and
forwards every other request to the control socket ``T`` of a test's Studio, so that the shell's windows load that
Studio's pages. It ends on SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import signal
import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from feedbax.desktop.control import forward

HEALTH = "/_desktop/health"
PROTOCOL = 2
"""`SERVICE_PROTOCOL` of ``desktop/src-tauri/src/service.rs``."""


def _handler(release: str, contents: Path, control: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _answer(self) -> None:
            if self.path == HEALTH:
                self._reply(200, json.dumps({
                    "status": "ready", "protocol": PROTOCOL, "release": release, "installed_path": str(contents),
                }).encode(), "application/json")
                return
            length = int(self.headers.get("Content-Length") or 0)
            status, body = forward(control, self.command, self.path, self.rfile.read(length))
            self._reply(status, body, "application/x-ndjson" if self.path.endswith("/ticket") else "application/json")

        do_GET = do_POST = _answer

        def address_string(self) -> str:
            return "local"

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--contents", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args(argv)
    args.socket.unlink(missing_ok=True)
    server = socketserver.UnixStreamServer(str(args.socket), _handler(args.release, args.contents, args.control))
    args.socket.chmod(0o600)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    try:
        server.serve_forever()
    finally:
        server.server_close()
        args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
