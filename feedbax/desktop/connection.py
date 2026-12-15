"""The one client connection to a backend: a held ticket from the Service, exchanged for a session."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import httpx

from feedbax.desktop.control import held_ticket


class SessionRefused(RuntimeError):
    """The backend did not exchange the ticket for a session."""


@dataclass(frozen=True)
class Window:
    """A window's session: its project (None for a window that opens none), a client on the backend that serves
    it, and the ticket connection that holds the window open, so that a deploy does not restart Studio while the client
    uses it."""

    project: str | None
    client: httpx.Client
    held: ExitStack

    def close(self) -> None:
        self.held.close()

    def __enter__(self) -> Window:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_window(
    control: Path, request: dict, *, client: str, timeout: float, on_state: Callable[[str], None] | None = None,
) -> Window:
    """Open the project ``request`` selects, or the home backend when it selects none, as Studio's native client opens
    a window: a ticket from the Service's control socket ``control``, held for the life of the window and exchanged at
    the backend's origin for the window's session cookie.

    Raises ``Refused`` with the Service's fault, ``OSError`` when the socket does not answer, and
    ``SessionRefused`` when the backend refuses the exchange.
    """
    held = ExitStack()
    try:
        ready = held.enter_context(held_ticket(control, request, client=client, timeout=timeout, on_state=on_state))
        origin = ready["origin"]
        session = held.enter_context(httpx.Client(base_url=origin, headers={"Origin": origin}, timeout=60))
        try:
            exchanged = session.post("/_desktop/exchange", headers={"X-Feedbax-Ticket": ready["ticket"]})
        except httpx.HTTPError as error:
            raise SessionRefused(f"the backend at {origin} did not answer: {error!r}") from error
        if exchanged.status_code != 204:
            raise SessionRefused(f"the backend at {origin} refused the session: HTTP {exchanged.status_code} {exchanged.text}")
    except BaseException:
        held.close()
        raise
    return Window(ready["project"]["id"] if "project" in ready else None, session, held)
