"""An application whose one request never ends: it writes a byte to the descriptor it is given, then waits forever."""

import os
from threading import Event

from fastapi import FastAPI

HELD_VARIABLE = "FEEDBAX_TEST_HELD_FD"


def app() -> FastAPI:
    held_app = FastAPI()

    @held_app.get("/held")
    def held() -> None:
        os.write(int(os.environ[HELD_VARIABLE]), b"\0")
        Event().wait()

    return held_app
