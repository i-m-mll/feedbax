"""Run the real Studio backend with a compile session whose step order a test can hold.

While the file ``compile-gate`` exists in the Studio home, a session compiles the step it names before any other, and
then no other step until the file is removed, whatever the requests ask for. The session, its replies and its ``plan_step`` events are the real ones.
"""

import os
from pathlib import Path
from time import monotonic, sleep

from feedbax.planner.compile_session import CompileSession, StepAt
from tests.support.browser_seed_actions import NonSeed

_HOLD_SECONDS = 120


def _hold_steps(gate: Path) -> None:
    step = CompileSession._step

    def held(session: CompileSession, at: StepAt) -> None:
        first = gate.read_text().strip() if gate.exists() else at[1]
        if at[1] != first:
            named = (at[0], first)
            if named in session._order() and named not in session._state.published:
                step(session, named)
            deadline = monotonic() + _HOLD_SECONDS
            while gate.exists():
                if monotonic() >= deadline:
                    raise TimeoutError("The fixture did not release the compile gate.")
                sleep(.02)
        step(session, at)

    CompileSession._step = held


def __getattr__(name: str):
    if name != "app":
        raise AttributeError(name)
    from feedbax.web.serve import studio_app

    _hold_steps(Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve() / "compile-gate")
    globals()["app"] = app = studio_app()
    return app


def serve() -> int:
    from scripts.studio_dev import main

    if "FEEDBAX_OWNER_PID" not in os.environ:
        raise SystemExit("The held-compile fixture requires an owning test runner.")
    return main(backend_app="web.e2e.studio.fixtures.held_compile_backend:app")


ACTIONS = {"serve": NonSeed(serve, "starts a Studio backend whose compile a test can hold")}


if __name__ == "__main__":
    raise SystemExit(ACTIONS["serve"].command())
