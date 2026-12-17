"""Read retained results and current project observations for one admission batch."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeGuard

from packaging.utils import canonicalize_name

from feedbax import phases
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import CodeTrace, ReceiptEvidence
from feedbax.contracts.effective_success import ExcludedProduct, EvaluationSubjectValue, Success, select_bound_products
from feedbax.contracts.outputs import SUMMARY, joins_items
from feedbax.contracts.receipt_validity import FileDifference, InputDifference, ReceiptValidity, VersionNotice
from feedbax.contracts.refusal import LongReason
from feedbax.contracts.request_refs import ContentRef, LastMember, ProductRef, by_member
from feedbax.validity.admission import decide_validity, observe_files, observe_notice, output_form_differences
from feedbax.validity.environment import read_environment
from feedbax.persistence.evidence import RecordedFile, trace_files, walk_evidence
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.validity.registry import snapshot_registry
from feedbax.validity.source import RequestSources, SourceCatalog, admission_source_catalog, unkept

if TYPE_CHECKING:
    from feedbax.result_accounts import ResultView
    from feedbax.host.protocol import ReusePolicy
    from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.validity.kept import KeptValidity


def reuse_disposition(
    validity: ReceiptValidity, policy: ReusePolicy, *, quick: Callable[[], bool],
) -> Literal["reuse", "execute", "explicit_run", "unconfirmed"]:
    if validity.state == "current":
        return "reuse"
    if policy == "unconfirmed":
        return "unconfirmed"
    if policy == "automatic" and not quick():
        return "explicit_run"
    return "execute"


class ProjectValidity:
    """One lock and registry observation, shared across a saved Plan or admission."""

    def __init__(self, root: Path, registries: ApplicationRegistryBundle, kept: KeptValidity | None = None):
        self.root = root
        self.registries = registries
        self.kept = kept

    def refresh(self) -> ProjectValidity:
        return type(self)(self.root, self.registries, self.kept)

    @cached_property
    def _owners(self) -> dict[str, str]:
        return {
            source.package: distribution
            for source in self.registries.package_sources
            if (distribution := canonicalize_name(source.distribution)) != "feedbax"
        }

    @cached_property
    def _registry(self):
        return {
            (binding.family, binding.requested_key): binding
            for binding in snapshot_registry(self.registries, self._catalog)
        }

    @cached_property
    def _catalog(self):
        return admission_source_catalog(self.root, self._owners, ReceiptSummaries.studio())

    @property
    def roots(self) -> dict[str, Path]:
        """The named roots the project's traces record their files under."""
        return self._catalog.roots

    @cached_property
    def _sources(self) -> SourceCatalog:
        return self._catalog

    @property
    def sources(self) -> SourceCatalog:
        return self._sources

    @cached_property
    def environment_key(self) -> Hashable:
        """What a notice reads of the registry and the environment."""
        return tuple(sorted(self._registry.items())), tuple(sorted(self._environment.items()))

    @property
    def _kept(self) -> KeptValidity:
        assert self.kept is not None
        return self.kept

    @cached_property
    def kept_environment(self) -> int:
        """The number that names this observation's registry and environment among the kept values'."""
        return self._kept.environment(self)

    @cached_property
    def _environment(self):
        return read_environment(self.root).versions

    def _keeps(self, view: SuccessView) -> TypeGuard[ResultView]:
        from feedbax.result_accounts import ResultView

        return self.kept is not None and isinstance(view, ResultView)

    def inspect(
        self, view: SuccessView, published: PublishedSuccess, *,
        origins: Mapping[str, ContentObjectRef | ExcludedProduct] | None = None,
        checkpoint_differences: Sequence[InputDifference] = (), exact: bool = False,
    ) -> ReceiptValidity:
        """Whether ``published`` is current, and the evidence when it is not: its inputs against ``origins`` (by
        default, the authored results) and the files outside Feedbax its traces read. Compares digests only; what
        made it differently is its `notice`. An ``exact`` answer stats the files a kept answer read, for a decision
        to reuse the result or a command's status; otherwise a kept answer stands until the file feed names one of its files."""

        def decide(catalog: SourceCatalog) -> ReceiptValidity:
            inputs = (*checkpoint_differences, *current_input_differences(view, published.receipt, origins=origins))
            return decide_validity(
                published.ref, form_differences=output_form_differences(published.receipt), input_differences=inputs, file_differences=self._files(view, published, catalog),
            )

        with phases.attributed("validity"):
            if not self._keeps(view):
                return decide(self._sources)
            if origins is not None and all(
                isinstance(origin, ContentObjectRef) and (authored := view.authored_ref(request)) is not None
                and authored.root == origin.root
                for request, origin in origins.items()
            ):
                origins = None
            key = (
                "decision", view.store.root, self.root, published.ref.root,
                tuple(sorted(origins.items())) if origins is not None else None, tuple(checkpoint_differences),
            )
            return self._kept.keep(
                view, key, decide, sources=self._sources, root=self.root, request=published.receipt.request.id,
                exact=exact,
            )

    def _files(
        self, view: SuccessView, published: PublishedSuccess, catalog: SourceCatalog,
    ) -> tuple[FileDifference, ...]:
        """The observation of the files the traces of ``published`` read, which is a function of its receipt."""

        def observe(sources: SourceCatalog) -> tuple[FileDifference, ...]:
            return file_differences(view, published, sources)

        if not self._keeps(view):
            return observe(catalog)
        key = "files", view.store.root, self.root, published.ref.root
        return self._kept.keep(
            view, key, observe, sources=catalog, root=self.root, request=published.receipt.request.id,
        )

    def notice(self, view: SuccessView, published: PublishedSuccess) -> VersionNotice | None:
        """What differs between the code, registry and environment that made ``published`` and the present ones, or
        None when nothing does. Detail: read only for a result a response shows."""
        from feedbax.result_accounts import ResultView

        def observe(sources: SourceCatalog) -> VersionNotice | None:
            if published.receipt.evidence is None:
                return VersionNotice(traced=False)
            return observe_notice(
                receipt_traces(view, published.receipt), catalog=sources, registry=self._registry,
                environment=self._environment, read_object=view.read_source,
                keep=view.keep if isinstance(view, ResultView) else unkept,
            )

        with phases.attributed("notice"):
            if not self._keeps(view):
                return observe(self._sources)
            key = "notice", view.store.root, self.root, published.ref.root
            return self._kept.keep(
                view, key, observe, sources=self._sources, root=self.root, request=published.receipt.request.id,
                environment=self.kept_environment,
            )


class RequestValidity(ProjectValidity):
    """A Service request's observation, which looks at each source file once."""

    @cached_property
    def _sources(self) -> SourceCatalog:
        return RequestSources(self._catalog)


def file_differences(
    view: SuccessView, published: PublishedSuccess, catalog: SourceCatalog,
) -> tuple[FileDifference, ...]:
    """The files outside Feedbax that the evidence of ``published`` recorded and that now differ or were not
    settled."""
    if published.receipt.evidence is None:
        return ()
    return observe_files(recorded_files(view, published), catalog=catalog)


def recorded_files(view: SuccessView, published: PublishedSuccess) -> frozenset[RecordedFile]:
    """The files outside Feedbax that the evidence of ``published`` recorded, from the record of its receipt, which
    reads its traces only the first time."""
    return ReceiptSummaries.studio().files(
        published.ref,
        lambda: (file for trace in receipt_traces(view, published.receipt) for file in trace_files(trace)),
    )


def receipt_traces(view: SuccessView, receipt: Success) -> tuple[CodeTrace, ...]:
    return tuple(evidence.trace for evidence in _receipt_evidence(view, receipt))


def _receipt_evidence(view: SuccessView, receipt: Success) -> Iterator[ReceiptEvidence]:
    evidence = view.read_result_evidence(receipt)
    if evidence is not None:
        yield evidence
        yield from walk_evidence(
            evidence.trace.prefixes, view.read_execution_evidence, lambda prefix: prefix.trace.prefixes,
        )


def elapsed(receipt: Success, view: SuccessView, *, beyond: timedelta | None = None) -> timedelta | None:
    """How long the attempt of ``receipt`` took, with those it continues; None when it recorded no evidence. With
    ``beyond``, the sum stops once it exceeds that."""
    if receipt.evidence is None:
        return None
    total = timedelta()
    for evidence in _receipt_evidence(view, receipt):
        total += evidence.provenance.ended_at - evidence.provenance.started_at
        if beyond is not None and total > beyond:
            break
    return total


def is_quick(receipt: Success, duration: timedelta, view: SuccessView) -> bool:
    """Whether the attempt of ``receipt`` is known to have taken at most ``duration``."""
    return (took := elapsed(receipt, view, beyond=duration)) is not None and took <= duration


def is_long(took: timedelta | None, threshold: timedelta) -> bool:
    """Whether a run that took ``took`` is long: at least ``threshold``, as a window judges the runs an edit removes
    (`removalCost`). A run with no known duration is not."""
    return took is not None and took >= threshold


def request_kind(request: str) -> str:
    """The kind of step a request id was made for: ``train``, ``evaluate``, ``analyze``, ..."""
    return request.partition(":")[0]


def long_reason(
    kind: str, threshold: timedelta, *, ended: tuple[Literal["failed", "interrupted"], timedelta] | None,
    last: Callable[[], timedelta | None], other: Callable[[], timedelta | None],
) -> LongReason | None:
    """Why a run of ``kind`` starts only when named or confirmed, or None when it may start unasked: it is a Train, or
    a run that `is_long` by ``threshold`` was its last attempt, ``ended`` without a result, by its ``last`` success, or by an
    ``other`` run of its step. A run with no known duration is not long. Each is read only when those before it do not
    answer."""
    if kind == "train":
        return LongReason(cause="train")
    if ended is not None and is_long(ended[1], threshold):
        return LongReason(cause=ended[0], seconds=round(ended[1].total_seconds()))
    if (took := last()) is not None and is_long(took, threshold):
        return LongReason(cause="last_run", seconds=round(took.total_seconds()))
    if (took := other()) is not None and is_long(took, threshold):
        return LongReason(cause="other_run", seconds=round(took.total_seconds()))
    return None


def current_input_differences(
    view: SuccessView, receipt: Success, *,
    origins: Mapping[str, ContentObjectRef | ExcludedProduct] | None = None,
    authenticate_origins: bool = False,
) -> tuple[InputDifference, ...]:
    from feedbax.persistence.metric_exclusion import exclusion_objects
    from feedbax.persistence.outputs import read_result

    decoded = view.read_request(receipt.request)
    differences = []
    for role, members in decoded.inputs.items():
        previous = by_member(receipt.inputs[role])
        for member in members:
            reference = member.reference
            items = previous.get(member.key, ())
            bound = items[0] if items else None
            matched = origins.get(reference.request_id) if origins is not None and isinstance(reference, ProductRef) else None
            if isinstance(matched, ExcludedProduct):
                assert isinstance(reference, ProductRef)
                exclusion_objects(view.store, matched, reference.request_id)
                if bound is not None:
                    differences.append(InputDifference(kind="input", role=role, member=member.key, before=bound.content, after=None))
                continue
            joined = isinstance(reference, ProductRef) and joins_items(reference.request_id, reference.role)
            named = tuple(item.selection.member for item in items if item.selection is not None) if joined else None
            if bound is None:
                if isinstance(matched, ContentObjectRef):
                    content = view.resolve(decoded, member, matched, (SUMMARY,) if joined else None)[0].content
                    differences.append(InputDifference(kind="input", role=role, member=member.key, before=None, after=content))
                elif authenticate_origins:
                    raise ValueError(f"Missing admitted producer for {role}/{member.key}.")
                continue
            if isinstance(reference, ContentRef) and authenticate_origins:
                view.resolve(decoded, member, None)
            if not isinstance(reference, ProductRef) or bound.checkpoint_bound:
                continue
            if bound.evaluation_subject is not None and not isinstance(reference.select, LastMember):
                continue
            origin = matched
            if authenticate_origins and origin is None:
                raise ValueError(f"Missing admitted producer for {role}/{bound.key}.")
            if origin is None:
                origin = view.authored_ref(reference.request_id)
            if not authenticate_origins and all(
                item.selection is not None and item.selection.receipt == origin for item in items
            ):
                continue

            content: ContentRef | None = None
            selected: tuple[tuple[ContentRef, object], ...] = ()
            if origin is None and bound.evaluation_subject is not None:
                terminal = view.terminal_train_subject(reference.request_id)
                if terminal is not None:
                    content = terminal.model.content
            elif origin is not None:
                if authenticate_origins:
                    selected = tuple(
                        (item.content, item.descriptor) for item in view.resolve(decoded, member, origin, named)
                    )
                else:
                    try:
                        producer = view.read_receipt(origin)
                        products = (
                            tuple(item.product for item in read_result(view, origin).named(reference.role, named))
                            if named is not None else select_bound_products(decoded, reference, producer)[0]
                        )
                        selected = tuple((product.recorded, product.descriptor) for product in products)
                    except (KeyError, OSError, ValueError):
                        pass
                if selected:
                    content = selected[0][0]
            if bound.evaluation_subject is not None:
                value = EvaluationSubjectValue.model_validate(bound.descriptor)
                if content is not None and value.matches_terminal_model(content):
                    continue
            elif selected == tuple((item.content, item.descriptor) for item in items):
                continue
            differences.append(InputDifference(kind="input", role=role, member=member.key, before=bound.content, after=content))
    return tuple(differences)
