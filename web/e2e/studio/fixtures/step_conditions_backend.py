"""Run the real Studio backend with the conditions a test gives its steps.

- Every Train fails at once with the worker's typed failure, so a submitted Train's runs are `failed` with the Host's
  reason.
- While the file ``admission-gate`` exists in the Studio home, a submission waits before it is admitted.
- While the file ``check-fault`` exists, each check of a step's statuses meets a Host that is unavailable.
- The ``compile-gate`` and ``check-gate`` files hold compiles and checks as in `held_compile_backend`.

A step that cannot run has its cause in the project the test seeds.
"""

import os
from pathlib import Path

from pytest import MonkeyPatch

from tests.support import minimal_worker
from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.held_compile_backend import hold_gates, wait_while


def _hold_admission(gate: Path) -> None:
    from feedbax.jobs import JobService

    admit = JobService.admit_plan

    def held(self, *args, **kwargs):
        wait_while(gate)
        return admit(self, *args, **kwargs)

    JobService.admit_plan = held


def _fail_checks(fault: Path) -> None:
    from feedbax.host import HostError
    from feedbax.web.services.project_plan import ProjectPlanService

    check = ProjectPlanService._check_steps

    def failing(self, *args, **kwargs):
        if fault.exists():
            raise HostError("unavailable", "The fixture's Host is unavailable.")
        return check(self, *args, **kwargs)

    ProjectPlanService._check_steps = failing


def __getattr__(name: str):
    if name != "app":
        raise AttributeError(name)
    from feedbax.web.serve import studio_app

    home = Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve()
    hold_gates(home)
    _hold_admission(home / "admission-gate")
    _fail_checks(home / "check-fault")
    minimal_worker.train_with(MonkeyPatch(), home, fail=True)
    globals()["app"] = app = studio_app()
    return app


def serve() -> int:
    from scripts.studio_dev import main

    if "FEEDBAX_OWNER_PID" not in os.environ:
        raise SystemExit("The step-conditions fixture requires an owning test runner.")
    return main(backend_app="web.e2e.studio.fixtures.step_conditions_backend:app")


ACTIONS = {"serve": NonSeed(serve, "starts a Studio backend whose Trains fail and whose compile, checks and admission a test can hold, and whose checks it can fail")}


if __name__ == "__main__":
    raise SystemExit(ACTIONS["serve"].command())
