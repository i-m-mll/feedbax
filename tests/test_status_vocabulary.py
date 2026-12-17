"""A shown name for every status the server can send, and none for a status it cannot."""

import json
from pathlib import Path
from typing import get_args

import pytest

from feedbax.contracts.execution_target import OffTarget, OpeningStep, ReadyTarget, UnreachableTarget
from feedbax.contracts.jobs import (
    CheckpointScore, GpuStock, JobStatus, PowerState, RemoteSessionState, RunPodProblemCode, RunPodRoute,
)
from feedbax.contracts.validation_placement import PlacementLocation

VOCABULARY = Path(__file__).parents[1] / "web/src/components/activity/vocabulary.json"


def _states(model) -> set[str]:
    return set(get_args(model.model_fields["state"].annotation))


# Each group's server values, and the keys only the page draws (a status it derives, not one the server sends).
# `runpodProblem` has no key for `refused`, which the page words with the format `runpodRefused`, naming the route.
GROUPS: dict[str, tuple[set[str], set[str]]] = {
    "run": ({status.value for status in JobStatus}, {"version"}),
    "machine": (set(get_args(RemoteSessionState)) | _states(ReadyTarget) | _states(OffTarget) | _states(UnreachableTarget),
                {"unavailable"}),
    "power": (set(get_args(PowerState)), set()),
    "openingStep": (set(get_args(OpeningStep)), set()),
    "openingStage": (set(get_args(OpeningStep)), set()),
    "evaluationPlacement": (set(get_args(PlacementLocation)), set()),
    "checkpoint": (set(get_args(CheckpointScore)), {"requested"}),
    "runpodProblem": (set(get_args(RunPodProblemCode)) - {"refused"}, {"none"}),
    "runpodRoute": (set(get_args(RunPodRoute)), set()),
    "stock": (set(get_args(GpuStock)), set()),
}
# Groups the server declares no enum for: free-text phases and the page's own change and definition kinds.
UNDECLARED = {"phase", "validity", "definition"}


def test_every_status_group_is_checked_or_declared_undeclared() -> None:
    groups = set(json.loads(VOCABULARY.read_text())["status"])
    assert groups == set(GROUPS) | UNDECLARED


@pytest.mark.parametrize("group", sorted(GROUPS))
def test_status_group_matches_its_enum(group: str) -> None:
    server, page_only = GROUPS[group]
    shown = set(json.loads(VOCABULARY.read_text())["status"][group])
    assert not page_only & server
    assert shown == server | page_only, (
        f"unnamed: {sorted(server - shown)}; named but not sent: {sorted(shown - server - page_only)}"
    )
