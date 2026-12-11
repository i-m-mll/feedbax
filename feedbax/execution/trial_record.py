"""Project trial execution records into Studio's transport contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from bisect import bisect_left
from itertools import accumulate
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from pydantic import JsonValue

from feedbax.contracts._request_codec import same_typed_value

from feedbax.contracts.trial_record import (
    TaskEpochShare, TaskSignalAggregate, TaskTimelineCue, TaskVariableRange, TrialAggregate, TrialRecord,
    TrialRecords, TrialSetEntry, TrialTerm, TrialTermAggregate,
)
from feedbax.contracts.member_family import FamilyPositions, StoredNamedFamilyMember, family_member_count
from feedbax.contracts.rollout_dataset import intervention_key
from feedbax.contracts.stored_members import scoped_set_member_id
if TYPE_CHECKING:
    from feedbax.contracts.task_document import TaskDocument
    from feedbax.tasks.document import Trial


_PERCENTILES = (5, 25, 50, 75, 95)


class SetChoices:
    """The entries and members a trial can get of one Set used in trials. It answers "which is choice n" from the
    entries' member counts and binds only the member asked for.

    Choices are numbered from 1 in the expanded order of ``entries``. A trial's variable ``axis`` holds its choice
    (or, for a Listed Set, the member's key). With co-occurring entries each member has a variable of its own, true
    where the trial got that member."""

    def __init__(
        self, axis: str, set: str, cooccurring: bool, entries: Mapping[str, StoredNamedFamilyMember],
    ) -> None:
        self.axis = axis
        self.set = set
        self.cooccurring = cooccurring
        self._ids = tuple(entries)
        self._entries = entries
        self._ends = tuple(accumulate(family_member_count(id, entry) for id, entry in entries.items()))
        self._positions: dict[str, FamilyPositions] = {}
        self._variables: dict[str, int] | None = None

    @property
    def count(self) -> int:
        return self._ends[-1] if self._ends else 0

    def _family(self, id: str) -> FamilyPositions:
        if id not in self._positions:
            self._positions[id] = FamilyPositions(id, self._entries[id])
        return self._positions[id]

    def _start(self, index: int) -> int:
        return self._ends[index - 1] if index else 0

    def entry(self, choice: int) -> TrialSetEntry:
        """The entry and member of choice ``choice``, from 1."""
        if not 1 <= choice <= self.count:
            raise IndexError(f"Set {self.set!r} has no choice {choice}; it has {self.count}.")
        index = bisect_left(self._ends, choice)
        member = self._family(self._ids[index]).at(choice - 1 - self._start(index))
        return TrialSetEntry(
            axis=self.axis, set=self.set, entry=member.source_key, member=member.key if member.coordinates else None,
            label=member.value.label,
        )

    def choice_of(self, key: str) -> int | None:
        """The choice numbered for the member with ``key``, or none where no entry has one."""
        for index, id in enumerate(self._ids):
            if key == id or key.startswith(f"{id}-"):
                if (ordinal := self._family(id).ordinal(key)) is not None:
                    return self._start(index) + ordinal + 1
        return None

    def entries_got(self, variables: Mapping[str, object]) -> list[TrialSetEntry]:
        """The entries one trial got of this Set, in choice order."""
        if not self.cooccurring:
            if self.axis not in variables:
                return []
            value = np.asarray(variables[self.axis]).item()
            choice = self.choice_of(value) if isinstance(value, str) else value if type(value) is int else None
            return [self.entry(choice)] if choice is not None and 1 <= choice <= self.count else []
        if self._variables is None:
            self._variables = {
                scoped_set_member_id(self.axis, positions.member_key(ordinal)): self._start(index) + ordinal + 1
                for index, id in enumerate(self._ids)
                for positions in (self._family(id),)
                for ordinal in range(positions.count)
            }
        chosen = sorted(
            choice for name, value in variables.items()
            if (choice := self._variables.get(name)) is not None and np.asarray(value).item() is True
        )
        return [self.entry(choice) for choice in chosen]


def trial_set_entries(variables: Mapping[str, object], choices: Sequence[SetChoices] | None) -> list[TrialSetEntry] | None:
    """The entries one trial got, read from its variables; none where the step uses no Set in trials."""
    if choices is None:
        return None
    return [entry for used in choices for entry in used.entries_got(variables)]


def trial_record(
    trial: Trial, *, id: str, epoch_ids: Sequence[str],
    terms: dict[str, TrialTerm],
    document: TaskDocument | None = None,
    set_choices: Sequence[SetChoices] | None = None,
) -> TrialRecord:
    timeline = [
        TaskTimelineCue(epoch=epoch, start=int(start), end=int(end), outcome=int(outcome))
        for epoch, start, end, outcome in zip(epoch_ids, *trial.epochs, strict=True)
    ]
    return TrialRecord(
        id=id,
        inits={key: np.asarray(value).tolist() for key, value in trial.inits.items()},
        inputs={key: np.asarray(value).tolist() for key, value in trial.inputs.items()},
        present={key: np.asarray(value).tolist() for key, value in trial.present.items()},
        variables={key: np.asarray(value).tolist() for key, value in trial.variables.items()},
        variable_defined={key: np.asarray(value).tolist() for key, value in (trial.variable_defined or {}).items()},
        timeline=timeline,
        terms=terms,
        intervention_windows={address: mask.tolist() for address, mask in intervention_windows(trial.inputs, document).items()},
        set_entries=trial_set_entries(trial.variables, set_choices),
    )


def shared_trial_records(trials: Sequence[TrialRecord]) -> TrialRecords:
    """Take the common leaves out of each serialized record, leaving its ID in place."""
    records = [trial.model_dump(mode="json") for trial in trials]
    ids = [record.pop("id") for record in records]
    shared = _take_common_leaves(records)
    return TrialRecords(
        kind="trials", shared=shared,
        trials=[{"id": id, **record} for id, record in zip(ids, records, strict=True)],
    )


def _take_common_leaves(records: list[dict[str, JsonValue]]) -> dict[str, JsonValue]:
    if not records:
        return {}
    shared = {}
    for key, first in list(records[0].items()):
        if any(key not in record for record in records[1:]):
            continue
        values = [record[key] for record in records]
        if isinstance(first, dict) and first:
            if all(isinstance(value, dict) and value for value in values):
                objects = [value for value in values if isinstance(value, dict)]
                if common := _take_common_leaves(objects):
                    shared[key] = common
                    for record, remaining in zip(records, objects, strict=True):
                        if not remaining:
                            del record[key]
        elif all(same_typed_value(first, value) for value in values[1:]):
            shared[key] = first
            for record in records:
                del record[key]
    return shared


def intervention_windows(inputs: Mapping[str, object], document: TaskDocument | None) -> dict[str, np.ndarray]:
    windows = {}
    if document is not None:
        for signal in document.signals:
            if signal.id not in inputs or (key := intervention_key(signal)) is None:
                continue
            active = np.asarray(inputs[signal.id], dtype=bool)
            windows[key] = active | windows.get(key, False)
    return windows


def trial_weight_values(values: np.ndarray, defined: np.ndarray) -> list[float | None]:
    """Project a weight trace onto its valid trial steps for transport."""
    valid = defined & np.isfinite(values)
    return [value if keep else None for value, keep in zip(values.tolist(), valid.tolist(), strict=True)]


def _aggregate_signal(values: np.ndarray, present: np.ndarray) -> TaskSignalAggregate:
    percentiles = None
    if np.issubdtype(values.dtype, np.number):
        flat = values.reshape(*values.shape[:2], prod(values.shape[2:])).astype(float)
        masked = np.where(present[..., None], flat, np.nan)
        any_present = present.any(axis=0)
        with np.errstate(all="ignore"):
            quantiles = np.nanpercentile(masked[:, any_present], _PERCENTILES, axis=0) if any_present.any() else None
        at = iter(np.moveaxis(quantiles, 0, -1).tolist() if quantiles is not None else ())
        percentiles = [next(at) if here else None for here in any_present]
    return TaskSignalAggregate(presence=present.mean(axis=0).tolist(), percentiles=percentiles)


def _aggregate_term(terms: Sequence[TrialTerm]) -> TrialTermAggregate:
    steps = np.asarray([term.steps for term in terms], dtype=bool)
    reduced = [term.value for term in terms if term.value is not None]
    samples = [term.values for term in terms]
    percentiles = None
    if all(value is not None for value in samples):
        bands = _aggregate_signal(np.asarray(samples), steps).percentiles
        if bands is not None:
            percentiles = [band[0] if band is not None else None for band in bands]
    return TrialTermAggregate(
        problems=terms[0].problems,
        steps=steps.mean(axis=0).tolist(),
        covered=float(np.mean([term.covered for term in terms])),
        value=float(np.mean(reduced)) if reduced else None,
        percentiles=percentiles,
    )


def aggregate_trials(trials: Sequence[TrialRecord], n_steps: int) -> TrialAggregate:
    """Shares and spread over a cohort of trials from the same pairing."""
    if not trials:
        return TrialAggregate(kind="aggregate", epochs=[], signals={}, variables={})

    steps = np.arange(n_steps)
    epochs = []
    for cues in zip(*(trial.timeline for trial in trials), strict=True):
        starts = np.asarray([cue.start for cue in cues])[:, None]
        ends = np.asarray([cue.end for cue in cues])[:, None]
        inside = (steps >= starts) & (steps < ends)
        epochs.append(TaskEpochShare(epoch=cues[0].epoch, share=inside.mean(axis=0).tolist()))
    interventions = dict.fromkeys(address for trial in trials for address in trial.intervention_windows)
    inactive = np.zeros(n_steps, dtype=bool)
    return TrialAggregate(
        kind="aggregate",
        epochs=epochs,
        signals={
            name: _aggregate_signal(np.asarray([trial.inputs[name] for trial in trials]),
                                    np.asarray([trial.present[name] for trial in trials], dtype=bool))
            for name in trials[0].inputs
        },
        variables={
            name: TaskVariableRange(least=values.min(axis=0).tolist(), greatest=values.max(axis=0).tolist())
            for name in trials[0].variables
            for values in (np.asarray([trial.variables[name] for trial in trials]),)
        },
        terms={
            name: _aggregate_term([trial.terms[name] for trial in trials])
            for name in trials[0].terms
        },
        interventions={
            address: np.mean([trial.intervention_windows.get(address, inactive) for trial in trials], axis=0).tolist()
            for address in interventions
        },
    )
