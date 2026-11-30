"""Authored label parts for the validation trials of a planned row."""

from collections.abc import Callable, Iterable, Mapping

from feedbax.contracts.expression_sequence import structural_integer
from feedbax.contracts.expression_storage import lower_expression
from feedbax.contracts.expression_values import NameValue, ValueBase
from feedbax.contracts.member_family import NamedIndexValue, member_selections
from feedbax.contracts.project import Document
from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW
from feedbax.contracts.rollout_dataset import trial_variable_key
from feedbax.contracts.set_document import read_set
from feedbax.contracts.task_document import StoredTaskDocument, TaskDocument


type TrialNameParts = Mapping[str, tuple[str, ...]]
type TrialValueNames = Mapping[str, Mapping[str, str]]


def trial_name_parts(
    authored: StoredTaskDocument | None, task: TaskDocument, read: Callable[[str], Document | None],
) -> TrialNameParts:
    """Pair generated ids with their authored labels using the lowered Task's fixed Set choices."""
    base_names = authored.validation_trial_labels() if authored is not None else {}
    selectors = task.validation_set_choices()
    labels = {}
    expanded_sets = {}
    for variable in task.variables:
        if variable.set_choices is None or variable.id not in selectors:
            continue
        document = variable.set_choices.set
        if document not in expanded_sets:
            expanded_sets[document] = {
                member.key: member.label for member in member_selections(read_set(read, document).entries)
            }
        labels[variable.id] = {entry: expanded_sets[document][entry] for entry in selectors[variable.id]}
    names = {}
    for number, member in enumerate(task.validation_members(), 1):
        if member.id is None:
            continue
        base_label = base_names.get(member.base_id, "Trial 1" if member.base_id in (None, DEFAULT_SWEEP_ROW)
                                    else f"Trial {number}")
        parts = (base_label, *(labels[axis][entry] for axis, entry in sorted(member.set_entries.items())))
        names[member.id] = parts
    return names


def numbered_trial_parts(ids: Iterable[str]) -> TrialNameParts:
    """Python Tasks declare trial IDs and order, without a separate label rule."""
    return {id: (f"Trial {number}",) for number, id in enumerate(ids, 1)}


def trial_value_names(
    authored: StoredTaskDocument | None, task: TaskDocument, read: Callable[[str], Document | None],
) -> TrialValueNames:
    """Presentation names for stable listed Set entry IDs and directly assigned integer indices."""
    result: dict[str, dict[str, str]] = {}
    selectors = task.validation_set_choices()
    for variable in task.variables:
        if variable.id not in selectors or variable.set_choices is None:
            continue
        entries = read_set(read, variable.set_choices.set).entries
        result[trial_variable_key(variable.id)] = {
            member.key: member.label for member in member_selections(entries) if member.key in selectors[variable.id]
        }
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
