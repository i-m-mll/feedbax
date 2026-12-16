"""Each line marked `# misuse` is a mistake the step-number gate must report."""

from feedbax.contracts.step_numbers import StepIdentity, StepNames, StepNumber


def merge_tables(first: StepNames[str], second: StepNames[str]) -> object:
    return first | second  # misuse


def update_table(first: StepNames[str], second: StepNames[str]) -> None:
    first.update(second)  # misuse


def copy_table(first: StepNames[str]) -> object:
    return dict(first)  # misuse


def join_tables(first: StepNames[str], second: StepNames[str], identities: dict[StepIdentity, StepNumber]) -> object:
    return StepNames.planned(first, identities)  # misuse


def join_stored_tables(first: StepNames[str]) -> object:
    return StepNames.stored(first)  # misuse


def number_from_identity(identity: StepIdentity) -> StepNumber:
    return identity  # misuse


def identity_from_number(number: StepNumber) -> StepIdentity:
    return number  # misuse


def name_by_text(names: StepNames[str]) -> str:
    return names["source"]  # misuse
