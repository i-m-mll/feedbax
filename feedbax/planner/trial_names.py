"""Authored label parts for the validation trials of a planned row."""

from collections.abc import Callable, Iterable, Mapping, Sequence

from feedbax.contracts.expression_sequence import structural_integer
from feedbax.contracts.expression_storage import lower_expression
from feedbax.contracts.expression_values import NameValue, ValueBase
from feedbax.contracts.identity import freeze_json
from feedbax.contracts.member_family import NamedIndexValue, member_selections
from feedbax.contracts.project import Document
from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW, TrialSetField
from feedbax.contracts.rollout_dataset import listed_family_columns, listed_set_entry_key, listed_set_family_key, trial_variable_key
from feedbax.contracts.set_document import read_set
from feedbax.contracts.task_document import StoredTaskDocument, TaskDocument


type TrialNameParts = Mapping[str, tuple[str, ...]]
type TrialValueNames = Mapping[str, Mapping[str, str]]


def listed_set_axis_labels(
    task: TaskDocument, read: Callable[[str], Document | None], placements: Mapping[str, TrialSetField],
) -> dict[str, str]:
    """Resolve each listed selector's axis label from its placement or Set document."""
    axes = set(task.validation_set_axes)
    labels = {}
    for variable in task.variables:
        if variable.id not in axes or variable.set_choices is None:
            continue
        if (placement := placements.get(variable.id)) is not None and placement.axis.label is not None:
            labels[variable.id] = placement.axis.label
        else:
            source = read(variable.set_choices.set)
            if source is not None and source.label is not None:
                labels[variable.id] = source.label
    return labels


def _listed_coordinate_labels(task: TaskDocument, read: Callable[[str], Document | None]) -> dict[str, dict[str, str]]:
    selectors = task.validation_set_choices()
    expanded_sets = {}
    labels = {}
    for variable in task.variables:
        axis = variable.id
        if variable.set_choices is None or axis not in selectors:
            continue
        document = variable.set_choices.set
        if document not in expanded_sets:
            authored = read_set(read, document).entries
            expanded_sets[document] = authored, {member.key: member for member in member_selections(authored)}
        authored, expanded = expanded_sets[document]
        selected = tuple(expanded[key] for key in selectors[axis])
        labels[trial_variable_key(axis)] = {member.key: member.label for member in selected}
        labels[listed_set_entry_key(axis)] = {
            member.source_key: authored[member.source_key].label for member in selected
        }
        names: dict[str, dict[str, set[str]]] = {}
        for name, column in listed_family_columns(variable.set_choices, selectors[axis]).items():
            coordinate = listed_set_family_key(axis, name)
            for member, value in zip(selected, column.values, strict=True):
                if value is not None and isinstance((authored[member.source_key].over or {})[name], dict):
                    names.setdefault(coordinate, {}).setdefault(str(value), set()).add(member.coordinate_names[name])
        labels.update({coordinate: {key: next(iter(values)) for key, values in members.items() if len(values) == 1}
                       for coordinate, members in names.items()})
    return labels


def trial_name_parts(
    authored: StoredTaskDocument | None, task: TaskDocument, read: Callable[[str], Document | None],
) -> TrialNameParts:
    """Pair generated ids with their authored labels using the lowered Task's fixed Set choices."""
    base_names = authored.validation_trial_labels() if authored is not None else {}
    coordinates = _listed_coordinate_labels(task, read)
    labels = {axis: coordinates[trial_variable_key(axis)] for axis in task.validation_set_choices()}
    names = {}
    for number, member in enumerate(task.validation_members(), 1):
        if member.id is None:
            continue
        base_label = base_names.get(member.base_id, "Trial 1" if member.base_id in (None, DEFAULT_SWEEP_ROW)
                                    else f"Trial {number}")
        parts = (base_label, *(labels[axis][entry] for axis, entry in sorted(member.set_entries.items())))
        names[member.id] = parts
    return freeze_json(names)


def numbered_trial_parts(ids: Iterable[str]) -> TrialNameParts:
    """Python Tasks declare trial IDs and order, without a separate label rule."""
    return freeze_json({id: (f"Trial {number}",) for number, id in enumerate(ids, 1)})


def trial_labels(ids: Sequence[str], names: TrialNameParts) -> dict[str, str]:
    """Render the parts that distinguish these members of the cohort."""
    known = [names[id] for id in ids if id in names]
    varying = {index for index, parts in enumerate(zip(*known)) if len(set(parts)) > 1}
    return {
        id: " · ".join(part for index, part in enumerate(parts) if index in varying) or parts[0]
        for id in ids if (parts := names.get(id)) is not None
    }


def trial_coordinate_value_names(
    names: TrialValueNames, *, dimension: str, ids: tuple[str, ...], parts: TrialNameParts,
) -> TrialValueNames:
    """The trials' own names along ``dimension``, then ``names``, the Task's value names (`trial_value_names`)."""
    return freeze_json({dimension: trial_labels(ids, parts or numbered_trial_parts(ids)), **names})


def trial_value_names(
    authored: StoredTaskDocument | None, task: TaskDocument, read: Callable[[str], Document | None],
) -> TrialValueNames:
    """Presentation names for stable listed Set entry IDs and directly assigned integer indices."""
    result = _listed_coordinate_labels(task, read)
    if authored is None:
        return result
    integers = {variable.id for variable in task.variables if variable.type.base == ValueBase.INTEGER
                and not variable.type.shape and variable.count is None}
    names: dict[str, dict[str, set[str]]] = {}
    for rule in task.validation_trials:
        stored = authored.validation_trials.get(rule.id) if rule.id is not None else None
        if stored is None or stored.over is None:
            continue
        for variable, expression in rule.variables.items():
            if variable not in integers or not isinstance(expression, NameValue):
                continue
            options = stored.over.get(expression.reference)
            if not isinstance(options, dict):
                continue
            for option in options.values():
                if not isinstance(option, NamedIndexValue) or option.label is None:
                    continue
                try:
                    value = structural_integer(lower_expression(option.value))
                except ValueError:
                    continue
                names.setdefault(variable, {}).setdefault(str(value), set()).add(option.label)
    result.update({trial_variable_key(variable): {value: next(iter(labels)) for value, labels in values.items()
                                                 if len(labels) == 1}
                   for variable, values in names.items()})
    return result
