"""Fields a dataset consumer names, and the problem when a stack omits one."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from feedbax.contracts.base import SharedModel
from feedbax.contracts.dataset_selectors import SettingPath, selector_field_reads
from feedbax.contracts.figure_document import FigureDocument, VariableBinding, layer_bindings
from feedbax.contracts.member_stack import MEMBER, OmittedField
from feedbax.contracts.operation import DatasetInputPort
from feedbax.contracts.table_document import TableDocument


@dataclass(frozen=True)
class OperationReads:
    port: DatasetInputPort
    parameters: BaseModel
    setting_paths: Mapping[str, SettingPath]
    settings_read: frozenset[str] = frozenset()
    """Fields the settings read that no port or selector names, such as the variables a formula names."""


type DatasetReader = OperationReads | FigureDocument | TableDocument


class DatasetInputNames(SharedModel):
    """The labels the current project shows for a dataset input's members and fields."""

    members: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    fields: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)


def _encoding_fields(path: str, encoding: str | VariableBinding) -> Iterator[tuple[str, str]]:
    if isinstance(encoding, str):
        yield path, encoding
    else:
        yield path, encoding.variable
        yield from ((f"{path}.select.{name}", name) for name in encoding.select)


def reader_fields(reader: DatasetReader, role: str, dimensions: Collection[str]) -> Iterator[tuple[str, str]]:
    """Each declared field a reader needs from its role, with its authored path."""
    if isinstance(reader, OperationReads):
        port = reader.port.for_dimensions(dimensions)
        yield from ((f"inputs.{role}", name) for name in (*port.variables, *port.coordinates))
        yield from (
            (f"params.{setting}", name)
            for setting, name in selector_field_reads(
                port, reader.parameters.model_dump(mode="json", by_alias=True), reader.setting_paths,
            )
        )
        yield from (("params", name) for name in sorted(reader.settings_read))
    elif isinstance(reader, FigureDocument):
        for layer in reader.layers:
            if layer.role != role:
                continue
            yield from (
                (".".join(binding.path), binding.name) for binding in layer_bindings(reader, layer)
                if isinstance(binding.name, str) and not (binding.kind == "group" and binding.name == MEMBER)
            )
    elif reader.dataset == role:
        yield from ((f"select.{name}", name) for name in reader.select)
        for index, column in enumerate(reader.columns):
            yield from _encoding_fields(f"columns.{index}.value", column.value)


class OmittedDatasetField(ValueError):
    def __init__(self, path: str, detail: str):
        super().__init__(detail)
        self.path = path


def omitted_field_errors(
    reader: DatasetReader, role: str, dimensions: Collection[str],
    omitted: Mapping[str, OmittedField], keys: Sequence[str], names: DatasetInputNames,
) -> Iterator[OmittedDatasetField]:
    """Explain each omission only on a reader of that field."""
    for path, field in reader_fields(reader, role, dimensions):
        if (absence := omitted.get(field)) is None:
            continue
        field_label = names.fields.get(field, absence.label)
        label = f"“{field_label}”" if field_label else "The selected field"

        def group(indices: tuple[int, ...]) -> str:
            return ", ".join(
                f"“{name}”" if name is not None else "an unnamed run"
                for name in dict.fromkeys(names.members.get(keys[index]) for index in indices)
            )

        details = []
        if absence.missing:
            details.append(f"{label} is missing from {group(absence.missing)}.")
        if len(absence.groups) > 1:
            different = " and ".join(group(indices) for indices in absence.groups)
            details.append(f"{label} differs between {different}.")
        yield OmittedDatasetField(path, " ".join(details))
