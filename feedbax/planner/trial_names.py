"""Authored label parts for the validation trials of a planned row."""

from collections.abc import Callable, Iterable, Mapping

from feedbax.contracts.member_family import member_selections
from feedbax.contracts.project import Document
from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW
from feedbax.contracts.set_document import read_set
from feedbax.contracts.task_document import StoredTaskDocument, TaskDocument


type TrialNameParts = Mapping[str, tuple[str, ...]]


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
