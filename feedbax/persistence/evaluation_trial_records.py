"""Store and project trial records alongside a rollout's numerical data."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING

from pydantic import Field, ValidationError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_registry import Evaluation
from feedbax.contracts.expression_values import DrawValue, Level, ValueBase
from feedbax.contracts.rollout_dataset import (
    EPOCH_FIELDS, RolloutModelOutput, point_field as _point_field, task_field as _task_field,
    term_field as _term_field, trial_variable_key,
)
from feedbax.contracts.semantic_values import model_state_address, retained_model_address, semantic_key
from feedbax.contracts.studio_place import path_parts
from feedbax.contracts.trial_clock import TrialClockChoice, TrialMeanOptions
from feedbax.contracts.trial_record import TaskTimelineCue, TrialRecord, TrialStateTrack, TrialTerm
from feedbax.execution.trial_clock import TrialClockRecord
from feedbax.execution.trial_places import BoundTermPlaces, TrialPlacePlan, finite_points, project_term_places
from feedbax.execution.trial_record import SetChoices, intervention_windows, trial_set_entries, trial_weight_values

if TYPE_CHECKING:
    from feedbax.contracts.dataset import DatasetDescriptor
    from feedbax.contracts.retained_state import RetainedStateField
    from feedbax.contracts.task_document import TaskDocument
    from feedbax.dataset import Dataset, Variable
    from feedbax.execution.evaluation_fields import EvaluationFields
    from feedbax.execution.trial_execution import TrialEvaluation
    from feedbax.tasks.document import TrialSource


class RecordedTrialLayout(StrictModel):
    """Static field layout shared by all members of one evaluation and every run of its request, whatever it keeps."""

    epochs: tuple[str, ...]
    positions: tuple[str, ...]
    configurations: tuple[str, ...]
    discrete_variables: tuple[str, ...] = ()
    observations: dict[str, str] = Field(default_factory=dict)
    """Model origin addresses and their dataset variables, including shared raw state."""
    term_places: dict[str, BoundTermPlaces] = Field(default_factory=dict)

    def mean_options(self) -> TrialMeanOptions:
        return TrialMeanOptions(
            by=[TrialClockChoice(id=variable) for variable in self.discrete_variables],
            align=[TrialClockChoice(id=epoch) for epoch in dict.fromkeys(self.epochs)],
        )


def read_trial_layout(descriptor: DatasetDescriptor) -> RecordedTrialLayout:
    """Require a retained trial layout understood by the current Store reader."""
    try:
        return RecordedTrialLayout.model_validate(descriptor.attrs.get("trial_record"))
    except ValidationError as error:
        raise ValueError("The retained trial layout is unreadable. Run Evaluate again.") from error


def trial_dataset_fields(
    task: TrialSource, evaluated: TrialEvaluation, *,
    declaration: EvaluationFields, leading: tuple[str, ...], document: TaskDocument | None = None,
    observation_origins: tuple[tuple[str, str], ...] = (),
    states: Sequence[RetainedStateField] = (),
    model_outputs: tuple[RolloutModelOutput, ...] = (),
) -> tuple[dict[str, Variable], dict[str, Variable]]:
    """The fields a run keeps of its Task, its Objective and the Model outputs it samples (``model_outputs``), and the
    coordinates of its Task variables. An Objective's observation of one of the Model's ``states`` is that state's
    field, not one of its own."""
    import numpy as np

    from feedbax.trial_dataset_coordinates import trial_variable_coordinates

    trial = evaluated.trials
    fields: dict[str, Variable] = {}
    coords = trial_variable_coordinates(task.interface, trial.variables, dimension="trial", leading=leading, task=document)

    def put(path, value):
        if declaration.kept(path):
            fields[path] = declaration.variable(path, value, leading)

    for field, values in zip(
        EPOCH_FIELDS, trial.epochs, strict=True,
    ):
        put(field, values)
    for key, value in trial.inits.items():
        put(_task_field("initial", key), value)
    for key, value in trial.inputs.items():
        put(semantic_key("task", "output", (), key), value)
        put(_task_field("presence", key), trial.present[key])
    for key, value in trial.variables.items():
        path = trial_variable_key(key)
        if path in coords:
            continue
        put(path, value)
    for key, value in (trial.variable_defined or {}).items():
        put(_task_field("variable_defined", key), value)
    for address, mask in intervention_windows(trial.inputs, document).items():
        put(_task_field("intervention_window", address), mask)
    for name, trace in (evaluated.term_traces or {}).items():
        put(_term_field("steps", name), trace.steps)
        if trace.values is not None:
            put(_term_field("values", name), np.where(trace.steps, trace.values, 0.0))
        if trace.weight is not None:
            defined = trace.weight.defined & np.isfinite(trace.weight.value)
            put(_term_field("weights", name), np.where(defined, trace.weight.value, 0.0))
            put(_term_field("weight_defined", name), defined)
        put(_term_field("trial_coverage", name), trace.covered)
        put(_term_field("trial_values", name), np.where(trace.covered, trace.reduced.value, 0.0))
        for index, observed in enumerate(trace.points):
            values, defined = finite_points(observed.value, observed.defined)
            put(_point_field(name, index, "values"), values)
            put(_point_field(name, index, "defined"), defined)
    observed = set(_state_addresses(states))
    for operand, origin in observation_origins:
        path = semantic_key("model", "output", (), origin)
        if origin in observed or not declaration.kept(path):
            continue
        observed.add(origin)
        samples = evaluated.retained[operand]
        if not np.isfinite(samples).all():
            raise FloatingPointError(f"Nonfinite observations at {origin}")
        put(path, samples)
    for output in model_outputs:
        samples = np.asarray(evaluated.history[output.key])
        if not np.isfinite(samples).all():
            raise FloatingPointError(f"Nonfinite observations at {output.address}")
        put(output.key, samples)
    return fields, coords


def recorded_trial_layout(
    task: TrialSource, *, document: TaskDocument | None, states: Sequence[RetainedStateField],
    model_outputs: Sequence[RolloutModelOutput], observation_origins: tuple[tuple[str, str], ...],
    places: TrialPlacePlan | None,
) -> RecordedTrialLayout:
    """The trial layout of every run of a request, whatever it keeps: from the Task, every Model state and root
    output the request can record (``states``, ``model_outputs``) and what its Objective observes."""
    raw_states = _state_addresses(states)
    observations = {
        origin: raw_states.get(origin, semantic_key("model", "output", (), origin)) for _, origin in observation_origins
    }
    positions = [field.key for field in states if field.position]
    for output in model_outputs:
        observations[output.address] = output.key
        if output.reset_readable and output.type.space == "point" and output.type.shape == (2,):
            positions.append(output.key)
    choices = {
        variable.id for variable in document.variables
        if isinstance(variable.value, DrawValue) and variable.value.family == "choice"
    } if document is not None else set()
    if document is not None:
        # All rows of a fixed cohort assign the same fields. Each one has a finite
        # authored set of values in this evaluation, even for real-valued positions.
        choices.update(document.validation_trials[0].variables, document.validation_set_axes)
    return RecordedTrialLayout(
        epochs=task.epochs,
        positions=tuple(positions),
        configurations=tuple(field.key for field in states if field.configuration),
        discrete_variables=tuple(
            value.id for value in task.interface.variables
            if value.level < Level.STEP and (value.type.base != ValueBase.REAL or value.id in choices)
        ),
        observations=observations,
        term_places=places.terms if places is not None else {},
    )


def _state_addresses(states: Sequence[RetainedStateField]) -> dict[str, str]:
    """Each Model state's address with its field; a Delay's carry has none."""
    return {
        model_state_address(field.key).to_text(): field.key for field in states if field.key.startswith("/v1/model/state/")
    }


def clock_fields(summary: DatasetDescriptor) -> tuple[str, ...]:
    """The outputs a trial clock reads besides ``summary``, whose descriptor is ``summary``: the epoch boundaries, and
    each discrete variable its run records as an output of its own rather than as a coordinate of ``summary``."""
    held = summary.variables.keys() | summary.coords.keys()
    return (*EPOCH_FIELDS, *(
        key for key in map(trial_variable_key, read_trial_layout(summary).discrete_variables) if key not in held
    ))


def read_trial_timeline(
    dataset: Dataset, selection: tuple[int, ...], layout: RecordedTrialLayout,
) -> list[TaskTimelineCue]:
    return [
        TaskTimelineCue(epoch=epoch, start=start, end=end, outcome=outcome)
        for epoch, start, end, outcome in zip(
            layout.epochs,
            dataset.data("epoch_start", selection).tolist(),
            dataset.data("epoch_end", selection).tolist(),
            dataset.data("epoch_outcome", selection).tolist(),
            strict=True,
        )
    ]


def read_trial_clock(
    dataset: Dataset, trial_id: str, selection: tuple[int, ...], layout: RecordedTrialLayout,
) -> TrialClockRecord:
    """Read only the discrete variables and epoch boundaries used by the clock."""
    return TrialClockRecord(
        id=trial_id,
        values={
            variable: dataset.data(trial_variable_key(variable), selection).tolist()
            for variable in layout.discrete_variables
        },
        timeline=read_trial_timeline(dataset, selection, layout),
        state_time=dataset.data("state_time"),
    )


def read_trial_record(
    dataset: Dataset, trial_id: str, selection: tuple[int, ...], layout: RecordedTrialLayout,
    set_choices: Sequence[SetChoices] | None = None,
) -> TrialRecord:
    """Read exactly the selected member, without touching unrelated retained states, and name the Set entries it got
    from ``set_choices``."""
    groups: dict[str, dict] = {}
    descriptor = dataset.descriptor
    for path in (*descriptor.variables, *descriptor.coords):
        parts = path_parts(path)
        if len(parts) == 4 and parts[:2] == ("v1", "task"):
            _, _, facet, key = parts
            groups.setdefault(facet, {})[key] = dataset.data(path, selection).tolist()
    term_names = (
        path_parts("/" + path)[-1] for path in dataset.descriptor.variables if path.startswith("objective/steps/")
    )
    def point(name: str, index: int) -> Evaluation | None:
        values = _point_field(name, index, "values")
        if values not in dataset.descriptor.variables:
            return None
        return Evaluation(
            dataset.data(values, selection),
            dataset.data(_point_field(name, index, "defined"), selection),
        )

    terms = {}
    for name in term_names:
        covered = dataset.data(_term_field("trial_coverage", name), selection).item()
        values_field = _term_field("values", name)
        weights_field = _term_field("weights", name)
        relations, places = project_term_places(layout.term_places.get(name), partial(point, name))
        terms[name] = TrialTerm(
            steps=dataset.data(_term_field("steps", name), selection).tolist(),
            covered=covered,
            values=(
                dataset.data(values_field, selection).tolist()
                if values_field in dataset.descriptor.variables else None
            ),
            value=dataset.data(_term_field("trial_values", name), selection).item() if covered else None,
            weights=trial_weight_values(
                dataset.data(weights_field, selection), dataset.data(_term_field("weight_defined", name), selection),
            ) if weights_field in dataset.descriptor.variables else None,
            relations=relations,
            places=places,
        )
    return TrialRecord(
        id=trial_id, inits=groups.get("initial", {}), inputs=groups.get("output", {}),
        present=groups.get("presence", {}), variables=groups.get("variable", {}),
        set_entries=trial_set_entries(groups.get("variable", {}), set_choices),
        variable_defined=groups.get("variable_defined", {}), timeline=read_trial_timeline(dataset, selection, layout),
        terms=terms,
        intervention_windows=groups.get("intervention_window", {}),
        states={
            retained_model_address(name).to_text(): read_position_track(dataset, name, selection)
            for name in layout.positions if name in descriptor.variables
        },
        configurations={
            model_state_address(name).to_text(): dataset.data(name, selection).tolist()
            for name in layout.configurations
        },
    )


def read_position_track(dataset: Dataset, name: str, selection: tuple[int, ...]) -> TrialStateTrack:
    field = dataset.descriptor.variables[name]
    values = dataset.data(name, selection)
    if field.frame != "world" or values.shape != (dataset.descriptor.dimensions["state_time"], 2):
        raise ValueError("The retained position has an incompatible state layout.")
    return TrialStateTrack(samples=values.tolist(), units=field.units, frame=field.frame)


def read_linear_state_track(dataset: Dataset, name: str, span: slice, selection: tuple[int, ...]) -> TrialStateTrack:
    """Project a planar effector from the reset-inclusive vector of the selected trial."""
    from numpy import isfinite

    values = dataset.data(name, selection)
    if values.ndim != 2 or values.shape[0] != dataset.descriptor.dimensions["state_time"]:
        raise ValueError("The retained linear state has an incompatible time axis.")
    positions = values[:, span]
    if positions.shape[1] != 2 or not isfinite(positions).all():
        raise ValueError("The retained linear state has an incompatible position slice.")
    return TrialStateTrack(samples=positions.tolist(), units="m", frame="world")
