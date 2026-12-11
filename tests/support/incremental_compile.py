"""Compiles in which each project reuses the work of the compile before, as a project's compile session does."""

from collections.abc import Iterable

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import BaseReaders
from feedbax.planner.project_plan import ProjectPlan, RunKey, _PlanWork, compiler_authority, open_compiler


class Incremental:
    """Each call compiles from the previous call's work, unless the code or registries differ from its."""

    def __init__(self) -> None:
        self.work: _PlanWork | None = None
        self.authority: tuple[object, ...] = ()

    def __call__(
        self, project: Project, registries: ApplicationRegistryBundle, *, source_runs: Iterable[RunKey] = (),
        readers: BaseReaders = BaseReaders(),
    ) -> ProjectPlan:
        authority = compiler_authority(registries)
        previous = self.work if authority == self.authority else None
        compiler = open_compiler(
            project, readers, registries, previous, source_runs=source_runs, retain_definitions=False,
        )
        plan = compiler.plan()
        self.work, self.authority = compiler.work, authority
        return plan
