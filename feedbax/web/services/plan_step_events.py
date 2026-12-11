"""The steps compiled and checked in each project, appended to the backend's journal for the event connections."""

from __future__ import annotations

from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled
from feedbax.feeds import Journal

type PlanStepEvent = StudioPlanStepCompiled | StudioPlanStepChecked | StudioPlanCheckFailed


class PlanStepEvents:
    """Each step compiled or checked, as one change of its project's steps in the backend's journal."""

    def __init__(self, journal: Journal) -> None:
        self.journal = journal

    def publish(self, event: PlanStepEvent) -> None:
        name = f"steps:{event.project_id}"
        self.journal.append((name,), {name: event})
