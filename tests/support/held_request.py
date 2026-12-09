"""Applications that never finish: each writes a byte to the descriptor it is given once its request has started."""

from concurrent.futures import ThreadPoolExecutor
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


def executor_app() -> FastAPI:
    """Its one request returns at once, leaving a task in a thread pool that never ends."""
    pending_app = FastAPI()
    pool = ThreadPoolExecutor(max_workers=1)

    @pending_app.get("/held")
    def held() -> None:
        pool.submit(Event().wait)
        os.write(int(os.environ[HELD_VARIABLE]), b"\0")

    return pending_app
