"""The optional list of variables an operation that reshapes a dataset passes on."""

from collections.abc import Mapping

from feedbax.builtins.summary_operations import _problem
from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name

VARIABLES_DESCRIPTION = "Variables to pass on; every variable of the input when absent."


def passed_variables(
    variables: Mapping[str, FieldDescriptor], chosen: tuple[Name, ...] | None,
) -> dict[str, FieldDescriptor] | tuple[ValidationFailure, ...]:
    """The input's variables that pass on: those ``chosen`` in order, or all of them."""
    if chosen is None:
        return dict(variables)
    if len(set(chosen)) != len(chosen):
        return _problem("variables", "Choose distinct variables.")
    if unknown := [name for name in chosen if name not in variables]:
        return _problem("variables", f"{unknown[0]} is not a variable of the input.")
    return {name: variables[name] for name in chosen}
