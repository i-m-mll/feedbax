"""Builders shared by the tests of map dims."""

from functools import cache

from tests.support.application_registry import application_registries, new_application_registry_bundle
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import PlannedAnalyzeRun, compile_project
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from tests.support import map_probe

MASSES = {"nominal": ("light", 0.5), "heavy": ("heavier", 3)}


@cache
def _operations():
    bundle = new_application_registry_bundle()
    source = DistributionSource("map_probe", "map-probe", "1.0")
    for function in (
        map_probe.align_each, map_probe.align_over, map_probe.summarize_each, map_probe.pair, map_probe.pair_left, map_probe.pair_over,
    ):
        bundle.operations.register_declaration(
            function, callable_declaration(function), key=f"map_probe.{function.__name__}", source=source,
        )
    bundle.seal()
    return bundle.operations


def _compile(definition):
    return compile_project(Project.model_validate(definition), application_registries(operations=_operations()))


def _plan(definition):
    plan = _compile(definition)
    assert not plan.diagnostics, plan.diagnostics
    return plan


def _card(plan, step="analyze"):
    (row,) = (row for row in plan.rows if isinstance(row, PlannedAnalyzeRun) and row.key.step == step)
    return row


def operations_of(definition):
    return definition["documents"]["velocity-analysis"]["payload"]["operations"]
