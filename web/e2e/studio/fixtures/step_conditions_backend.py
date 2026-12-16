"""Run the real Studio with the conditions a test gives its steps.

- Every Train fails at once on a defect, its worker raising `minimal_worker.FAILURE`, so a submitted Train's runs are
  `failed` with the Host's reason.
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
from web.e2e.studio.fixtures.studio_service import run


def _hold_admission(gate: Path) -> None:
    from feedbax.jobs import JobService

    admit = JobService.admit_plan

    def held(self, *args, **kwargs):
        wait_while(gate)
        return admit(self, *args, **kwargs)

    JobService.admit_plan = held


def _fail_checks(fault: Path) -> None:
    from feedbax.contracts.refusal import HostDidNotStart, Refused
    from feedbax.web.services.project_plan import ProjectPlanService

    check = ProjectPlanService._check_steps

    def failing(self, *args, **kwargs):
        if fault.exists():
            raise Refused(HostDidNotStart())
        return check(self, *args, **kwargs)

    ProjectPlanService._check_steps = failing


ENTRY = "web.e2e.studio.fixtures.step_conditions_backend"


def desktop_app():
    from web.e2e.studio.fixtures.studio_service import desktop_app

    home = Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve()
    hold_gates(home)
    _hold_admission(home / "admission-gate")
    _fail_checks(home / "check-fault")
    minimal_worker.train_with(MonkeyPatch(), home, fail=True)
    return desktop_app()


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio whose Trains fail and whose compile, checks and admission a test can hold, and whose checks it can fail")}


if __name__ == "__main__":
    run(ENTRY)
