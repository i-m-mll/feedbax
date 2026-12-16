"""A compiled or checked step's share of a plan as a numbered part, and what a reader that holds an earlier one lacks.

A reader (a window) names the parts it holds by their numbers. It is sent, for each step, the runs whose items differ
from those of the part it holds, and everything when it holds none: one message, `StudioPlanStepPart`, says which.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, count
from time import time_ns
from typing import Any

from feedbax.contracts.jobs import (
    StudioPlanMap, StudioPlanStepPart, StudioPlanStructure, StudioProjectWindowMap, StudioSavedTrainRuns,
)
from feedbax.planner.compile_session import StepAt

_numbers = count(time_ns() // 1000)
"""Counted from the microsecond the process began at, so a number names no part of an earlier backend process."""

_HEADER_ONLY = frozenset({"variants", "regroup_refused"})

type _Items = dict[str, list[Any]]
"""Items of a share, by the name of their list; ``""`` is the share's own ``rows``, the others its window map's."""


def _run(name: str, item: Any) -> str:
    return (item.to_key if name == "edges" else item.key).row


@dataclass(frozen=True, eq=False)
class PlanPart[ShareT: (StudioPlanStructure, StudioSavedTrainRuns)]:
    """One step's share, whole, under the number that names it."""

    at: StepAt
    number: int
    share: ShareT

    @cached_property
    def _split(self) -> tuple[dict[str, _Items], list[Any], list[Any]]:
        """Each run's items, in the order of the runs; the step's own Problems; and those that name no step."""
        map = self.share.window_map
        assert map is not None
        runs: dict[str, _Items] = {row.key.row: defaultdict(list) for row in map.rows}
        own, loose = [], []
        lists: Iterable[tuple[str, list[Any]]] = chain((("", self.share.rows),), map)
        for name, items in lists:
            if name in _HEADER_ONLY or name == "steps":
                continue
            if name == "problems":
                for problem in items:
                    if problem.at.variant is None or problem.at.step is None:
                        loose.append(problem)
                    else:
                        (own if (run := runs.get(problem.at.row)) is None else run[name]).append(problem)
            else:
                for item in items:
                    runs[_run(name, item)][name].append(item)
        return runs, own, loose

    def differs(self, earlier: PlanPart[ShareT]) -> bool:
        """Whether the share says anything that ``earlier`` did not."""
        runs, own, loose = self._split
        before, owned, unplaced = earlier._split
        return list(runs) != list(before) or runs != before or loose != unplaced or self._step_differs(earlier, own, owned)

    def _step_differs(self, earlier: PlanPart[ShareT], own: list[Any], owned: list[Any]) -> bool:
        assert self.share.window_map is not None and earlier.share.window_map is not None
        return (
            own != owned or self.share.window_map.steps != earlier.share.window_map.steps
            or isinstance(self.share, StudioSavedTrainRuns) and isinstance(earlier.share, StudioSavedTrainRuns)
            and self.share.host_answered != earlier.share.host_answered
        )

    def sent(self, held: PlanPart[ShareT] | None, revision: str) -> ShareT:
        """The share in ``revision`` as a reader that holds ``held`` is sent it.

        Its lists hold each run that differs, with all its items but the edges it had; the step's record with its own
        Problems, when one of them differs; and the Problems that name no step, always. A step's Problems are in the
        order of its runs, its own first, so that a reader puts them in one order however it was sent them.
        """
        map = self.share.window_map
        assert map is not None
        runs, own, loose = self._split
        stated = StudioPlanStepPart(variant=self.at[0], step_id=self.at[1], part=self.number)
        steps = map.steps
        if held is not None:
            stated.since = held.number
            if held is self:
                changed, own, steps = (), [], []
            else:
                before, owned, _ = held._split
                differ = {run: items for run, items in runs.items() if items != before.get(run)}
                same = {
                    run for run, items in differ.items()
                    if run in before and (edges := items.get("edges")) and edges == before[run].get("edges")
                }
                stated.same_edges = [run for run in differ if run in same]
                changed = tuple({**items, "edges": []} if run in same else items for run, items in differ.items())
                if list(runs) != list(before):
                    stated.rows = list(runs)
                if not self._step_differs(held, own, owned):
                    own, steps = [], []
        else:
            changed = tuple(runs.values())

        def listed(name: str) -> list[Any]:
            return [item for items in changed for item in items.get(name, ())]

        return self.share.model_copy(update={
            "revision": revision, "rows": listed(""), "parts": [stated],
            "window_map": map.model_copy(update={
                "steps": steps, "problems": [*loose, *own, *listed("problems")],
                **{name: listed(name) for name in type(map).model_fields if name not in {*_HEADER_ONLY, "steps", "problems"}},
            }),
        })


def next_part[ShareT: (StudioPlanStructure, StudioSavedTrainRuns)](
    at: StepAt, share: ShareT, earlier: PlanPart[ShareT] | None,
) -> PlanPart[ShareT]:
    """The part of ``share``: ``earlier`` itself when the share says nothing else."""
    part = PlanPart(at, next(_numbers), share)
    return part if earlier is None or part.differs(earlier) else earlier


def held_parts[ShareT: (StudioPlanStructure, StudioSavedTrainRuns)](
    kept: Iterable[Mapping[StepAt, PlanPart[ShareT]]], held: frozenset[int],
) -> dict[StepAt, PlanPart[ShareT]]:
    """By step, the part of those ``kept`` that a reader who names the numbers ``held`` holds, its latest."""
    found: dict[StepAt, PlanPart[ShareT]] = {}
    for part in chain.from_iterable(parts.values() for parts in kept) if held else ():
        if part.number in held and ((other := found.get(part.at)) is None or other.number < part.number):
            found[part.at] = part
    return found


def joined_lists(shares: Iterable[StudioPlanMap | StudioProjectWindowMap], header: StudioPlanMap) -> dict[str, list[Any]]:
    """The lists of ``header``, each with those of ``shares`` after it, in their order."""
    shares = tuple(shares)
    return {
        name: getattr(header, name) if name in _HEADER_ONLY
        else [*getattr(header, name), *chain.from_iterable(getattr(share, name) for share in shares)]
        for name in StudioPlanMap.model_fields
    }
