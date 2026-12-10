"""Authored rollout parameters and saved Evaluate dataset schema identities."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Literal, Protocol

from pydantic import Field, TypeAdapter, field_validator

from feedbax.contracts.authored_canonical import canonical_sha256
from feedbax.contracts.base import SharedModel, StrictModel, sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.identity import derived_once, read_payload
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument

if TYPE_CHECKING:
    from feedbax.compiler.graph import GraphKeySchedule
    from feedbax.contracts.graph import GraphSpec
    from feedbax.contracts.objective_document import ObjectiveDocument

STUDIO_DEFAULT_EVALUATION_TYPE = "feedbax.studio.default_eval"
ROLLOUT_TYPE = "feedbax.rollout"
STATES_SCHEMA = "feedbax.candidate.evaluate.states.v1"
RAW_STATES_SCHEMA = "feedbax.candidate.evaluate.raw_states.v1"
_MAX_TRIALS = 10_000

type VariationEdits = tuple[OverridePatch, ...] | dict[str, OverridePatch]


class EveryCondition(StrictModel):
    kind: Literal["every_condition"]


class SelectedConditions(StrictModel):
    kind: Literal["conditions"]
    ids: tuple[str, ...] = Field(min_length=1)


class SampleTrials(StrictModel):
    kind: Literal["sample"]
    count: int = Field(strict=True, ge=1, le=_MAX_TRIALS)


RolloutTrialSet = Annotated[EveryCondition | SelectedConditions | SampleTrials, Field(discriminator="kind")]
_TRIAL_RULE = TypeAdapter(RolloutTrialSet)


class TrialIdsFromCode(Enum):
    DETERMINED_BY_CODE = "determined_by_code"


type RolloutTrialSelection = tuple[str, ...] | TrialIdsFromCode


class DocumentTrialCohort(Protocol):
    @property
    def condition_ids(self) -> tuple[str, ...]: ...

    def validation_trial_families(self) -> Mapping[str, tuple[str, ...]]: ...


def trial_indices(ids: tuple[str, ...], conditions: tuple[str, ...]) -> tuple[int, ...]:
    if len(set(conditions)) != len(conditions):
        raise ValueError("Task conditions have duplicate coordinates.")
    if len(set(ids)) != len(ids):
        raise ValueError("Trial IDs must be distinct.")
    indices = {name: index for index, name in enumerate(conditions)}
    result = []
    for name in ids:
        if conditions:
            if name not in indices:
                raise ValueError(f"Unknown Task condition {name!r}.")
            result.append(indices[name])
        else:
            if re.fullmatch(r"0|[1-9][0-9]{0,3}", name) is None or int(name) >= _MAX_TRIALS:
                raise ValueError(f"Invalid Task sample ID {name!r}.")
            result.append(int(name))
    return tuple(result)


def resolve_trial_ids(
    raw: object, task: DocumentTrialCohort | PythonTaskSelection,
    *, python_conditions: tuple[str, ...] | None = None,
) -> RolloutTrialSelection:
    """Read the ordered trial selection from an authored rule and its effective Task."""
    rule = _TRIAL_RULE.validate_python(raw)
    python = isinstance(task, PythonTaskSelection)
    conditions = python_conditions if python else task.condition_ids
    if isinstance(rule, SampleTrials):
        if conditions:
            raise ValueError("This Task declares a fixed cohort. Select its conditions.")
        return tuple(map(str, range(rule.count)))
    if conditions is None:
        if isinstance(rule, EveryCondition):
            return TrialIdsFromCode.DETERMINED_BY_CODE
        if len(set(rule.ids)) != len(rule.ids):
            raise ValueError("Trial IDs must be distinct.")
        if any(not name.strip() for name in rule.ids):
            raise ValueError("Expected nonempty trial IDs.")
        return rule.ids
    if not conditions:
        raise ValueError("This Task declares a sampler. Choose a sample count.")
    if isinstance(rule, EveryCondition):
        ids = conditions
    else:
        families = {} if isinstance(task, PythonTaskSelection) else task.validation_trial_families()
        ids = tuple(member for name in rule.ids for member in families.get(name, (name,)))
    trial_indices(ids, conditions)
    return ids


def authored_rollout_settings(raw: object) -> RolloutSettings:
    """The rollout settings of an Evaluate's parameters, read once for each distinct payload, so that rows with equal
    settings share them and their variation is keyed by identity."""
    if not isinstance(raw, dict):
        return RolloutSettings.model_validate(raw)
    return read_payload(RolloutSettings, {name: value for name, value in raw.items() if name not in {"trial_set", "trials"}})


def authored_variation(edits: VariationEdits) -> Iterator[tuple[str, OverridePatch]]:
    entries = sorted(edits.items()) if isinstance(edits, dict) else enumerate(edits)
    for name, edit in entries:
        yield pointer(("params", "variation", str(name))), edit


def _shared_edit(edit: object) -> object:
    if not isinstance(edit, dict):
        return edit
    try:
        return read_payload(OverridePatch, edit)
    except ValueError:
        return edit  # Validation of the settings refuses it, at its own place.


type Retention = Literal["raw_states", "observations"] | tuple[str, ...]
"""What a rollout keeps per step: every Model state, every Model output, or the listed fields."""


def retained_states_schema(retention: Retention) -> str:
    return RAW_STATES_SCHEMA if retention == "raw_states" else STATES_SCHEMA


class RolloutSettings(SharedModel):
    seed: int = Field(strict=True, ge=0, lt=2**32)
    trial_policy: Literal["paired"] = "paired"
    retention: Literal["raw_states", "observations"] | tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        default="raw_states", title="Retain",
        json_schema_extra={"x-feedbax-choices": {"raw_states": "States", "observations": "Outputs"}},
    )
    """Every Model state, every Model output, or the listed per-step fields; per-trial fields are always kept."""
    variation: VariationEdits = ()
    input_bindings: dict[str, str | None] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("retention")
    @classmethod
    def _distinct_fields(cls, value):
        if not isinstance(value, str) and len(set(value)) != len(value):
            raise ValueError("Each kept field is listed once.")
        return value

    @field_validator("variation", mode="before")
    @classmethod
    def _shared_edits(cls, value):
        """Read each edit once for each distinct content, so settings that differ elsewhere share their edits."""
        if isinstance(value, dict):
            return {name: _shared_edit(edit) for name, edit in value.items()}
        if isinstance(value, (list, tuple)):
            return tuple(map(_shared_edit, value))
        return value

    @field_validator("variation")
    @classmethod
    def _ordered_variation(cls, value):
        if not isinstance(value, dict):
            return value
        if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in value):
            raise ValueError("expected path-safe variation edit IDs")
        paths = {edit.path for edit in value.values()}
        if len(paths) != len(value):
            raise ValueError("named edits have duplicate targets")
        for path in paths:
            while "." in path:
                path = path.rpartition(".")[0]
                if path in paths:
                    raise ValueError(f"named edits overlap at {path!r}")
        return value

    @property
    def kept_fields(self) -> frozenset[str] | None:
        """The listed per-step fields an Evaluate keeps, or none when it keeps a whole class of them."""
        return None if isinstance(self.retention, str) else frozenset(self.retention)

    @property
    def states_schema(self) -> str:
        return retained_states_schema(self.retention)


class RolloutParameters(RolloutSettings):
    trial_set: RolloutTrialSet
    best_variant_tasks: dict[str, TaskDocument | PythonTaskSelection] = Field(
        default_factory=dict, exclude_if=lambda value: not value,
    )

    @derived_once
    def condition_id(self) -> str:
        payload = self.model_dump(mode="json")
        # The trial key schedule qualifies the request, but does not name a different condition.
        edits = payload["variation"]
        for edit in edits.values() if isinstance(edits, dict) else edits:
            if edit["path"] == "task" and isinstance(task := edit.get("value"), dict):
                task.pop("validation_trial_keys", None)
        if self.best_variant_tasks:
            for task in payload["best_variant_tasks"].values():
                task.pop("validation_trial_keys", None)
            return canonical_sha256({name: payload[name] for name in ("variation", "best_variant_tasks")})
        return canonical_sha256(payload["variation"])

    def for_best_candidate(self, key: str) -> RolloutParameters:
        """Use the planned Task for the authenticated winner, if that Task was edited."""
        task = self.best_variant_tasks.get(key)
        if task is None:
            return self
        variation = tuple(edit for _, edit in authored_variation(self.variation))
        replacement = OverridePatch(op="replace", path="task", value=task.model_dump(mode="json"))
        return self.model_copy(update={"variation": (*variation, replacement)})


def rollout_objective_sha256(objective: ObjectiveDocument) -> str:
    return sha256_bytes(canonical_json_v2_bytes(objective.for_execution().model_dump(mode="json")))


class ResolvedRolloutMember(StrictModel):
    coordinate: int
    model_tree: Sha256
    model: Sha256
    task: Sha256
    trials: tuple[str, ...]
    replica_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ResolvedInitialRollout(StrictModel):
    initial_model: Sha256
    model: Sha256
    task: Sha256
    trials: tuple[str, ...]
    replica_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ResolvedSynthesizedRollout(StrictModel):
    model_tree: Sha256
    model: Sha256
    task: Sha256
    trials: tuple[str, ...]
    replica_ids: tuple[()] = ()


def rollout_semantics(
    graph: GraphSpec, schedule: GraphKeySchedule, task_source: TaskDocument | PythonTaskSelection,
    input_bindings: Mapping[str, str | None] | tuple[tuple[str, str], ...], source_overrides: Mapping[str, float],
) -> tuple[str, str]:
    """Identify the resolved model and task without using their numerical state."""
    from feedbax.contracts.task_document import TaskDocument

    if isinstance(task_source, TaskDocument):
        task_source = task_source.for_execution()
    model = sha256_bytes(canonical_json_v2_bytes({
        "graph": graph.model_dump(mode="json"),
        "key_schedule": schedule.model_dump(mode="json"),
        "source_overrides": source_overrides,
    }))
    task = sha256_bytes(canonical_json_v2_bytes({
        "source": task_source.model_dump(mode="json"),
        "input_bindings": dict(input_bindings),
    }))
    return model, task


class ResolvedRolloutBinding(StrictModel):
    """Scientific inputs bound by the worker before starting the paired rollout."""

    schema_id: Literal["feedbax.evaluate.binding.v1"] = "feedbax.evaluate.binding.v1"
    members: (
        Annotated[tuple[ResolvedRolloutMember, ...], Field(min_length=1)]
        | tuple[ResolvedInitialRollout] | tuple[ResolvedSynthesizedRollout]
    )
    objective: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    seed: int
    trial_policy: Literal["paired"]

    def digest(self) -> str:
        return sha256_bytes(canonical_json_v2_bytes(self.model_dump(mode="json")))


class CannotRun(ValueError):
    """A capability required by the authored request is unavailable."""

    def __init__(self, path: str, message: str):
        self.path = path
        self.reason = message
        super().__init__(f"{path}: {message}")
