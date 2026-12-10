"""Compare a receipt's recorded observations with the present project."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import CodeTrace, RegistryBinding, SourceDifference, SourcePath
from feedbax.contracts.receipt_validity import (
    EnvironmentDifference, FileDifference, InputDifference, ReceiptValidity, RegistryDifference,
    VersionNotice,
)
from feedbax.contracts.request_refs import ReferenceValue

if TYPE_CHECKING:
    from feedbax.validity.source import SourceCatalog


QUICK_RECEIPT_DURATION = timedelta(seconds=2)
LONG_RECEIPT_DURATION = timedelta(seconds=60)


def _canonical_order[T: ReferenceValue](items: Iterable[T]) -> tuple[T, ...]:
    distinct = {canonical_json_v2_bytes(item.model_dump(mode="json")): item for item in items}
    return tuple(distinct[key] for key in sorted(distinct))


def _registry_identity(binding: RegistryBinding) -> dict:
    return binding.model_dump(exclude={"version"})


def observe_differences(
    traces: Sequence[CodeTrace], *,
    catalog: SourceCatalog,
    registry: Mapping[tuple[str, str], RegistryBinding],
    environment: Mapping[str, str],
    read_object: Callable[[ContentObjectRef], bytes],
) -> tuple[VersionNotice, tuple[FileDifference, ...]]:
    """Read available source, file and metadata observations without imports or execution."""
    code = []
    outside_computation = []
    versions = []
    files = []
    for trace in traces:
        indeterminate = set(trace.indeterminate)
        indeterminate_files = set(trace.indeterminate_files)
        for source in trace.sources:
            difference = catalog.compare_source(
                source.path, source.content.sha256,
                lambda: read_object(source.content), source.entered,
            )
            if source.path in indeterminate:
                indeterminate.discard(source.path)
                difference = SourceDifference(
                    path=source.path, before=source.content.sha256,
                    after=_file_digest(catalog, source.path), status="indeterminate",
                    statements=difference.statements if difference else (),
                    functions=difference.functions if difference else (),
                )
            if difference is not None:
                packaging = source.host_product and (
                    difference.status != "changed" or difference.statements
                    or not set(difference.functions).isdisjoint(source.host_product)
                )
                (outside_computation if packaging else code).append(difference)
        outside_computation.extend(SourceDifference(
            path=path, before=None, after=_file_digest(catalog, path), status="indeterminate",
        ) for path in indeterminate)
        for binding in trace.registry:
            current = registry.get((binding.family, binding.requested_key))
            if current is None or _registry_identity(binding) != _registry_identity(current):
                code.append(RegistryDifference(before=binding, after=current))
        for recorded in trace.files:
            current_digest = _file_digest(catalog, recorded.path)
            unsettled = recorded.path in indeterminate_files
            indeterminate_files.discard(recorded.path)
            if current_digest != recorded.sha256 or unsettled:
                _file_read(
                    recorded.path, recorded.sha256, current_digest, "indeterminate" if unsettled else "changed",
                    code=code, files=files,
                )
        for path in indeterminate_files:
            _file_read(path, None, _file_digest(catalog, path), "indeterminate", code=code, files=files)
        versions.extend(
            EnvironmentDifference(distribution=name, before=version, after=environment.get(name))
            for name, version in trace.environment.items()
            if environment.get(name) != version
        )
    return VersionNotice(
        code=_canonical_order(code), outside_computation=_canonical_order(outside_computation),
        environment=_canonical_order(versions),
    ), _canonical_order(files)


def _file_read(
    path: SourcePath, before: str | None, after: str | None, status: Literal["changed", "indeterminate"], *,
    code: list, files: list,
) -> None:
    """A file inside Feedbax is part of the Feedbax version, so its change is a code notice; any other is evidence."""
    if path.scope == "feedbax":
        code.append(SourceDifference(path=path, before=before, after=after, status=status))
    else:
        files.append(FileDifference(path=path, before=before, after=after, status=status))


def _file_digest(catalog: SourceCatalog, path: SourcePath) -> str | None:
    try:
        return catalog.file_digest(path)
    except OSError:
        return None


def decide_validity(
    receipt: ContentObjectRef, *,
    notice: VersionNotice,
    input_differences: Sequence[InputDifference] = (),
    file_differences: Sequence[FileDifference] = (),
) -> ReceiptValidity:
    """A result is out of date only on evidence; what made it differently is a notice."""
    reasons = (*input_differences, *file_differences)
    shown = notice if notice != VersionNotice() else None
    return ReceiptValidity(receipt=receipt, state="stale" if reasons else "current", reasons=reasons, notice=shown)


def validity_reason(validity: ReceiptValidity) -> str | None:
    """Project the evidence that a result is out of date to the plain-text reason field."""
    descriptions: list[str] = []
    for reason in validity.reasons:
        match reason:
            case InputDifference(role=role, member=member, detail=detail):
                descriptions.append(f"Input {role}/{member} changed." if detail is None else detail)
            case FileDifference(path=path, status=status):
                detail = "could not be authenticated" if status == "indeterminate" else "changed"
                descriptions.append(f"File {path.scope}/{path.path} {detail}.")
    return " ".join(descriptions) or None
