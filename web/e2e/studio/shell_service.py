"""Stand in for the Service of a built desktop fixture, so that the fixture's shell opens a window onto a test Studio.

``python -m web.e2e.studio.shell_service --socket S --release R --contents C --control T`` listens on the
fixture's Service socket ``S``. It answers ``health`` as the Service of the release ``R`` installed at ``C`` does, and
forwards every other request to the control socket ``T`` of a test's Studio, so that the shell's windows load that
Studio's pages. It ends on SIGTERM.
"""

from __future__ import annotations

import argparse
import os
import platform
import signal
import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from feedbax.contracts.service import ServiceHealth, ServiceRuntimeInfo
from feedbax.desktop.control import OPERATION_ROUTE, forward
from feedbax.desktop.release import SERVICE_PROTOCOL

HEALTH = f"{OPERATION_ROUTE}/health"


def _handler(release: str, contents: Path, control: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _answer(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            request = self.rfile.read(length)
            if self.path == HEALTH:
                self._reply(200, ServiceHealth(
                    status="ready", protocol=SERVICE_PROTOCOL, release=release, installed_path=contents,
                    pid=os.getpid(), runtime=ServiceRuntimeInfo(
                        python="python", python_version=platform.python_version(), source_commit=None,
                    ),
                ).model_dump_json().encode(), "application/json")
                return
            status, body = forward(control, self.command, self.path, request)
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
