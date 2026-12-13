"""Run the detached Host or attach to a provisioned venue using stdio."""

import argparse
import asyncio
import json
import logging
import signal
import sys
from contextlib import suppress
from pathlib import Path

from feedbax.contracts.refusal import HostDisconnected, Refused, VenueUninitialized
from feedbax.host.client import HostClient
from feedbax.host.errors import defect_reply, refused_reply
from feedbax.host.io import encode
from feedbax.host.protocol import MAX_RPC_BYTES, JsonObject, MalformedCall, SessionAccess
from feedbax.host.session import SessionFence, initialize_session


async def run(root: Path, *, required_expiry_ms: int | None = None, lock: int | None = None) -> None:
    from feedbax.host.daemon import Host

    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    assert current is not None
    loop.add_signal_handler(signal.SIGTERM, current.cancel)
    loop.add_signal_handler(signal.SIGINT, current.cancel)
    with suppress(asyncio.CancelledError):
        await Host(root, required_expiry_ms=required_expiry_ms, lock=lock).run()


def _caller(message: JsonObject) -> SessionAccess | None:
    """The session `message` carries, or None when it carries none the Host could accept."""
    session = message.get("session")
    if not isinstance(session, dict):
        return None
    try:
        return SessionAccess(**session)
    except TypeError:
        return None


def attach(root: Path, *, start_host: bool) -> None:
    """Relay ordinary Host RPCs, each by a client that acts with its caller's session. Closing stdin only disconnects
    the relay."""
    interpreter = Path(sys.executable) if start_host else None
    while frame := sys.stdin.buffer.readline(MAX_RPC_BYTES + 1):
        reply: JsonObject
        try:
            if len(frame) > MAX_RPC_BYTES or not frame.endswith(b"\n"):
                raise MalformedCall("Expected a complete Host request within the size limit.")
            if SessionFence.load(root) is None:
                raise Refused(VenueUninitialized())
            message = json.loads(frame)
            if not isinstance(message, dict):
                raise MalformedCall("Expected a Host request object.")
            op = message.get("op")
            host = HostClient(root, interpreter=interpreter, session=_caller(message))
            reply = host.send(op if isinstance(op, str) else "", frame, timeout=65, start_host=start_host)
        except Refused as refused:
            reply = refused_reply(refused)
        except MalformedCall as error:
            reply = defect_reply(error, "the venue relay")
        except (OSError, EOFError, ValueError, TypeError):
            reply = refused_reply(Refused(HostDisconnected()))
        sys.stdout.buffer.write(encode(reply))
        sys.stdout.buffer.flush()
        if len(frame) > MAX_RPC_BYTES or not frame.endswith(b"\n"):
            return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("operation", choices=("serve", "attach", "init-session"), nargs="?", default="serve")
    parser.add_argument("--no-start", action="store_true")
    parser.add_argument("--require-session-until-ms", type=int, metavar="TIMESTAMP")
    parser.add_argument(
        "--lock-fd", type=int, metavar="FD", help="a descriptor of host.lock that the starting client took for this Host",
    )
    options = parser.parse_args()
    if options.no_start and options.operation != "attach":
        parser.error("--no-start requires attach")
    if options.require_session_until_ms is not None and options.operation != "serve":
        parser.error("--require-session-until-ms requires serve")
    if options.lock_fd is not None and options.operation != "serve":
        parser.error("--lock-fd requires serve")
    root = options.root.resolve()
    match options.operation:
        case "serve":
            logging.basicConfig(
                stream=sys.stderr, level=logging.INFO, format="%(asctime)s Host %(process)d %(levelname)s %(message)s",
            )
            try:
                asyncio.run(run(root, required_expiry_ms=options.require_session_until_ms, lock=options.lock_fd))
            except Refused as refused:
                logging.getLogger("feedbax.host").error("%s", refused)
                sys.exit(1)
        case "attach":
            attach(root, start_host=not options.no_start)
        case "init-session":
            data = sys.stdin.buffer.read(MAX_RPC_BYTES + 1)
            if len(data) > MAX_RPC_BYTES:
                parser.error("Session initialization request exceeds the size limit.")
            try:
                initialize_session(root, **json.loads(data))
            except Refused as refused:
                parser.exit(1, f"{refused.refusals[0].code}: {refused}\n")
            except (TypeError, ValueError, OSError):
                parser.exit(1, "Could not initialize the venue session.\n")


if __name__ == "__main__":
    main()
