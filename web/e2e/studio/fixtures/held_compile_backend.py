"""Run the real Studio backend with a compile session and status checks a test can hold.

- While the file ``compile-gate`` exists in the Studio home, a session compiles the step it names before any other, and
  then no other step until the file is removed, whatever the requests ask for. An empty file names no step.
- While the file ``check-gate`` exists, no step's statuses are checked: replies list the steps not yet checked as
  pending.

The session, its replies and its ``plan_step`` events are the real ones.
"""

import os
from pathlib import Path
from time import monotonic, sleep

from feedbax.planner.compile_session import CompileSession, StepAt
from tests.support.browser_seed_actions import NonSeed

_HOLD_SECONDS = 120


def wait_while(gate: Path) -> None:
    """Return once the file ``gate`` does not exist."""
    deadline = monotonic() + _HOLD_SECONDS
    while gate.exists():
        if monotonic() >= deadline:
            raise TimeoutError(f"The fixture did not remove {gate.name}.")
        sleep(.02)


def _hold_steps(gate: Path) -> None:
    step = CompileSession._step

    def held(session: CompileSession, at: StepAt) -> None:
        first = gate.read_text().strip() if gate.exists() else at[1]
        if at[1] != first:
            named = (at[0], first)
            state = session._stepping
            assert state is not None
            if named in state.order() and named not in state.published:
                step(session, named)
            wait_while(gate)
        step(session, at)

    CompileSession._step = held


def _hold_checks(gate: Path) -> None:
    from feedbax.web.services.project_plan import ProjectPlanService

    check = ProjectPlanService._check_steps

    def held(self, *args, **kwargs):
        wait_while(gate)
        return check(self, *args, **kwargs)

    ProjectPlanService._check_steps = held


def hold_gates(home: Path) -> None:
    """Make the gates in ``home`` hold compiles and checks, as the module describes."""
    _hold_steps(home / "compile-gate")
    _hold_checks(home / "check-gate")


def __getattr__(name: str):
    if name != "app":
        raise AttributeError(name)
    from feedbax.web.serve import studio_app

    hold_gates(Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve())
    globals()["app"] = app = studio_app()
    return app


def serve() -> int:
    from scripts.studio_dev import main

    if "FEEDBAX_OWNER_PID" not in os.environ:
        raise SystemExit("The held-compile fixture requires an owning test runner.")
    return main(backend_app="web.e2e.studio.fixtures.held_compile_backend:app")


ACTIONS = {"serve": NonSeed(serve, "starts a Studio backend whose compile and checks a test can hold")}


if __name__ == "__main__":
    raise SystemExit(ACTIONS["serve"].command())
