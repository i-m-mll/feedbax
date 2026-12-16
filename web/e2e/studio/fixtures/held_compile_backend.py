"""Run the real Studio with a compile session and status checks a test can hold.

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
from web.e2e.studio.fixtures.studio_service import run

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


ENTRY = "web.e2e.studio.fixtures.held_compile_backend"


def desktop_app():
    from web.e2e.studio.fixtures.studio_service import desktop_app

    hold_gates(Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve())
    return desktop_app()


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio whose compile and checks a test can hold")}


if __name__ == "__main__":
    run(ENTRY)
