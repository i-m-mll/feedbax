"""Store and project trial records alongside a rollout's numerical data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, ValidationError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_registry import Evaluation
from feedbax.contracts.expression_values import DrawValue, Level, ValueBase
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.rollout_dataset import XY, RolloutModelOutput, rollout_signal_field, trial_variable_key
from feedbax.contracts.semantic_values import model_state_address, retained_model_address, semantic_key
from feedbax.contracts.studio_place import path_parts
from feedbax.contracts.trial_clock import TrialClockChoice, TrialMeanOptions
from feedbax.contracts.trial_record import TaskTimelineCue, TrialRecord, TrialStateTrack, TrialTerm
from feedbax.execution.trial_clock import TrialClockRecord
from feedbax.execution.trial_places import BoundTermPlaces, TrialPlacePlan, finite_points, project_term_places
from feedbax.execution.trial_record import intervention_windows, trial_weight_values
from feedbax.trial_dataset_coordinates import trial_variable_coordinates

if TYPE_CHECKING:
    from feedbax.contracts.dataset import DatasetDescriptor
    from feedbax.contracts.task_document import TaskDocument
    from feedbax.dataset import Dataset, Variable
    from feedbax.execution.trial_execution import TrialEvaluation
    from feedbax.runtime.raw_state import RawStateLayout
    from feedbax.tasks.document import TrialSource


class RecordedTrialLayout(StrictModel):
    """Static field layout shared by all members of one evaluation."""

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


def _task_field(facet: str, name: str) -> str:
    return pointer(("v1", "task", facet, name))


def _term_field(facet: str, name: str) -> str:
    return "objective" + pointer((facet, name))


def _point_field(term: str, index: int, facet: str) -> str:
    return "objective" + pointer(("point_places", term, str(index), facet))


def trial_dataset_fields(
    task: TrialSource, evaluated: TrialEvaluation, layout: RawStateLayout, *,
    leading: tuple[str, ...], document: TaskDocument | None = None,
    observation_origins: tuple[tuple[str, str], ...] = (),
    places: TrialPlacePlan | None = None,
    model_outputs: tuple[RolloutModelOutput, ...] = (),
) -> tuple[dict[str, Variable], dict[str, Variable], RecordedTrialLayout]:
    import numpy as np

    from feedbax.dataset import Variable

    trial = evaluated.trials
    fields: dict[str, Variable] = {}
    coords = trial_variable_coordinates(task.interface, trial.variables, dimension="trial", leading=leading, task=document)
    trial_axes = (*leading, "trial")
    transition_axes = (*trial_axes, "transition")
    variable_levels = {value.id: value.level for value in task.interface.variables}
    signals = {value.id: value for value in task.interface.signals}

    def add_xy():
        if "xy" not in coords:
            coords["xy"] = Variable(np.asarray(XY.inline_values), XY.dims)

    def put(path, value, axes, *, point=False):
        array = np.asarray(value)
        additional = array.ndim - (len(axes) - len(leading))
        if point and additional == 1 and array.shape[-1] == 2:
            add_xy()
            fields[path] = Variable(
                array.reshape((1,) * len(leading) + array.shape), (*axes, "xy"),
                units="m", frame="world",
            )
        else:
            extra = tuple(f"{path}:axis{i}" for i in range(additional))
            fields[path] = Variable(array.reshape((1,) * len(leading) + array.shape), (*axes, *extra))

    for field, values in zip(
        ("epoch_start", "epoch_end", "epoch_outcome"), trial.epochs, strict=True,
    ):
        put(field, values, (*trial_axes, "epoch"))
    for key, value in trial.inits.items():
        put(_task_field("initial", key), value, trial_axes)
    for key, value in trial.inputs.items():
        signal = signals[key]
        name, descriptor = rollout_signal_field(key, signal.type, leading)
        array = np.asarray(value)
        fields[name] = Variable.from_field(
            array.reshape((1,) * len(leading) + array.shape),
            descriptor.model_copy(update={"dtype": None}), descriptor.dims,
        )
        if "xy" in descriptor.dims:
            add_xy()
        put(_task_field("presence", key), trial.present[key], transition_axes)
    for key, value in trial.variables.items():
        path = trial_variable_key(key)
        if path in coords:
            continue
        axes = transition_axes if variable_levels[key] == Level.STEP else trial_axes
        put(path, value, axes)
    for key, value in (trial.variable_defined or {}).items():
        put(_task_field("variable_defined", key), value, transition_axes)
    for address, mask in intervention_windows(trial.inputs, document).items():
        put(_task_field("intervention_window", address), mask, transition_axes)
    for name, trace in (evaluated.term_traces or {}).items():
        put(_term_field("steps", name), trace.steps, transition_axes)
        if trace.values is not None:
            put(_term_field("values", name), np.where(trace.steps, trace.values, 0.0), transition_axes)
        if trace.weight is not None:
            defined = trace.weight.defined & np.isfinite(trace.weight.value)
            put(_term_field("weights", name), np.where(defined, trace.weight.value, 0.0), transition_axes)
            put(_term_field("weight_defined", name), defined, transition_axes)
        put(_term_field("trial_coverage", name), trace.covered, trial_axes)
        put(_term_field("trial_values", name), np.where(trace.covered, trace.reduced.value, 0.0), trial_axes)
        for index, observed in enumerate(trace.points):
            values, defined = finite_points(observed.value, observed.defined)
            put(_point_field(name, index, "values"), values, transition_axes, point=True)
            put(_point_field(name, index, "defined"), defined, transition_axes)
    raw_states = {
        model_state_address(value.field.key).to_text(): value.field.key for value in layout.values
        if value.field.key.startswith("/v1/model/state/")
    }
    observations = {}
    for operand, origin in observation_origins:
        if origin in observations:
            continue
        if origin in raw_states:
            observations[origin] = raw_states[origin]
        else:
            path = semantic_key("model", "output", (), origin)
            samples = evaluated.retained[operand]
            if not np.isfinite(samples).all():
                raise FloatingPointError(f"Nonfinite observations at {origin}")
            put(path, samples, transition_axes)
            observations[origin] = path
    positions = [value.field.key for value in layout.values if value.field.position]
    for output in model_outputs:
        key = output.key
        descriptor = output.descriptor(leading)
        samples = np.asarray(evaluated.history[key])
        if not np.isfinite(samples).all():
            raise FloatingPointError(f"Nonfinite observations at {output.address}")
        fields[key] = Variable.from_field(
            samples.reshape((1,) * len(leading) + samples.shape), descriptor, descriptor.dims,
        )
        observations[output.address] = key
        if "xy" in descriptor.dims:
            add_xy()
            if output.reset_readable and descriptor.space == "point":
                positions.append(key)

    choices = {
        variable.id for variable in document.variables
        if isinstance(variable.value, DrawValue) and variable.value.family == "choice"
    } if document is not None else set()
    if document is not None:
        # All rows of a fixed cohort assign the same fields. Each one has a finite
        # authored set of values in this evaluation, even for real-valued positions.
        choices.update(document.validation_trials[0].variables, document.validation_set_axes)
    return fields, coords, RecordedTrialLayout(
        epochs=task.epochs,
        positions=tuple(positions),
        configurations=tuple(value.field.key for value in layout.values if value.field.configuration),
        discrete_variables=tuple(
            value.id for value in task.interface.variables
            if value.level < Level.STEP and (value.type.base != ValueBase.REAL or value.id in choices)
        ),
        observations=observations,
        term_places=places.terms if places is not None else {},
    )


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
) -> TrialRecord:
    """Read exactly the selected member, without touching unrelated retained states."""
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
    terms = {}
    for name in term_names:
        def point(index: int) -> Evaluation | None:
            values = _point_field(name, index, "values")
            if values not in dataset.descriptor.variables:
                return None
            return Evaluation(
                dataset.data(values, selection),
                dataset.data(_point_field(name, index, "defined"), selection),
            )

        covered = dataset.data(_term_field("trial_coverage", name), selection).item()
        values_field = _term_field("values", name)
        weights_field = _term_field("weights", name)
        relations, places = project_term_places(layout.term_places.get(name), point)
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
        variable_defined=groups.get("variable_defined", {}), timeline=read_trial_timeline(dataset, selection, layout),
        terms=terms,
        intervention_windows=groups.get("intervention_window", {}),
        states={
            retained_model_address(name).to_text(): read_position_track(dataset, name, selection)
            for name in layout.positions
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
