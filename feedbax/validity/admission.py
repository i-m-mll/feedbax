"""Compare a receipt's recorded observations with the present project."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, Literal

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import CodeTrace, RegistryBinding, SourceDifference, SourcePath
from feedbax.contracts.figure_document import PLOTLY_FIGURE_ROLE, PLOTLY_MEDIA_TYPE
from feedbax.contracts.receipt_validity import (
    EnvironmentDifference, FileDifference, InputDifference, OutputFormDifference, ReceiptValidity, RegistryDifference,
    VersionNotice,
)
from feedbax.contracts.request_refs import ReferenceValue
from feedbax.validity.source import Keep, unkept

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import Success
    from feedbax.persistence.evidence import RecordedFile
    from feedbax.validity.source import SourceCatalog


QUICK_RECEIPT_DURATION = timedelta(seconds=2)
LONG_RUN_THRESHOLD = timedelta(seconds=30)
"""The Long Run Threshold of a home whose settings store none."""


def _canonical_order[T: ReferenceValue](items: Iterable[T]) -> tuple[T, ...]:
    distinct = {canonical_json_v2_bytes(item.model_dump(mode="json")): item for item in items}
    return tuple(distinct[key] for key in sorted(distinct))


def _registry_identity(binding: RegistryBinding) -> dict:
    return binding.model_dump(exclude={"version"})


def observe_files(files: Iterable[RecordedFile], *, catalog: SourceCatalog) -> tuple[FileDifference, ...]:
    """The recorded files outside Feedbax that now differ or were not settled: evidence that a result is out of date.
    Compares digests only."""
    return _canonical_order(
        FileDifference(kind="file", path=path, before=before, after=after, status="indeterminate" if unsettled else "changed")
        for path, before, unsettled in files if path.scope != "feedbax"
        if (after := _file_digest(catalog, path)) != before or unsettled
    )


def observe_notice(
    traces: Sequence[CodeTrace], *,
    catalog: SourceCatalog,
    registry: Mapping[tuple[str, str], RegistryBinding],
    environment: Mapping[str, str],
    read_object: Callable[[ContentObjectRef], bytes],
    keep: Keep = unkept,
) -> VersionNotice | None:
    """What of the code, registry and environment that ``traces`` recorded differs now, read without imports or
    execution; None when nothing does. ``keep`` keeps each comparison of two contents of a source file."""
    code: list = [
        SourceDifference(kind="source", path=path, before=before, after=after, status=status)
        for path, before, after, status in _file_reads(traces, catalog) if path.scope == "feedbax"
    ]
    outside_computation = []
    versions = []
    for trace in traces:
        indeterminate = set(trace.indeterminate)
        for source in trace.sources:
            difference = catalog.compare_source(
                source.path, source.content.sha256,
                partial(read_object, source.content), source.entered, keep,
            )
            if source.path in indeterminate:
                indeterminate.discard(source.path)
                difference = SourceDifference(
                    kind="source",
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
            kind="source",
            path=path, before=None, after=_file_digest(catalog, path), status="indeterminate",
        ) for path in indeterminate)
        for binding in trace.registry:
            current = registry.get((binding.family, binding.requested_key))
            if current is None or _registry_identity(binding) != _registry_identity(current):
                code.append(RegistryDifference(kind="registry", before=binding, after=current))
        versions.extend(
            EnvironmentDifference(distribution=name, before=version, after=environment.get(name))
            for name, version in trace.environment.items()
            if environment.get(name) != version
        )
    notice = VersionNotice(
        code=_canonical_order(code), outside_computation=_canonical_order(outside_computation),
        environment=_canonical_order(versions),
    )
    return notice if notice != VersionNotice() else None


def _file_reads(
    traces: Sequence[CodeTrace], catalog: SourceCatalog,
) -> Iterator[tuple[SourcePath, str | None, str | None, Literal["changed", "indeterminate"]]]:
    """Each file a trace read that differs now or whose read was not settled. A file inside Feedbax is part of the
    Feedbax version, so its change is a code notice; any other is evidence."""
    for trace in traces:
        indeterminate_files = set(trace.indeterminate_files)
        for recorded in trace.files:
            current_digest = _file_digest(catalog, recorded.path)
            unsettled = recorded.path in indeterminate_files
            indeterminate_files.discard(recorded.path)
            if current_digest != recorded.sha256 or unsettled:
                yield recorded.path, recorded.sha256, current_digest, "indeterminate" if unsettled else "changed"
        for path in indeterminate_files:
            yield path, None, _file_digest(catalog, path), "indeterminate"


def _file_digest(catalog: SourceCatalog, path: SourcePath) -> str | None:
    try:
        return catalog.file_digest(path)
    except OSError:
        return None


RETIRED_FORMS: Mapping[tuple[str, str], str] = {(PLOTLY_FIGURE_ROLE, "application/json"): PLOTLY_MEDIA_TYPE}
"""By an output's name and the media type it was stored with, each form the present code no longer reads, with the
media type the code makes in its place. A figure's bytes named the jobs it read until it took a media type of its own."""


def retired_form(name: str, media_type: str | None) -> str | None:
    """The media type the present code makes in place of an output stored as ``name`` with ``media_type``, when it no
    longer reads that form."""
    return RETIRED_FORMS.get((name, media_type)) if media_type is not None else None


def output_form_differences(receipt: Success) -> tuple[OutputFormDifference, ...]:
    """The outputs ``receipt`` made or read in a form the present code no longer reads, from its media types alone."""
    recorded = (
        *((role, product.name, product.recorded.media_type) for role, members in receipt.products.items() for product in members),
        *(
            (role, member.selection.member, member.content.media_type)
            for role, members in receipt.inputs.items() for member in members if member.selection is not None
        ),
    )
    return tuple(dict.fromkeys(
        OutputFormDifference(kind="output_form", role=role, before=media_type, after=after)
        for role, name, media_type in recorded
        if media_type is not None and (after := retired_form(name, media_type)) is not None
    ))


def decide_validity(
    receipt: ContentObjectRef, *,
    form_differences: Sequence[OutputFormDifference],
    input_differences: Sequence[InputDifference] = (),
    file_differences: Sequence[FileDifference] = (),
) -> ReceiptValidity:
    """A result is out of date only on evidence; what made it differently is a notice, read apart."""
    reasons = (*form_differences, *input_differences, *file_differences)
    return ReceiptValidity(receipt=receipt, state="stale" if reasons else "current", reasons=reasons)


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
            case OutputFormDifference(role=role):
                descriptions.append(f"Output {role} is stored in an earlier form.")
    return " ".join(descriptions) or None
