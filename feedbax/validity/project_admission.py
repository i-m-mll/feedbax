"""Read retained results and current project observations for one admission batch."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from packaging.utils import canonicalize_name

from feedbax import phases
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import CodeTrace, ReceiptEvidence
from feedbax.contracts.effective_success import ExcludedProduct, EvaluationSubjectValue, Success, select_bound_product
from feedbax.contracts.receipt_validity import InputDifference, ReceiptValidity, VersionNotice
from feedbax.contracts.request_refs import ContentRef, LastMember, ProductRef
from feedbax.validity.admission import decide_validity, observe_differences
from feedbax.validity.admission_projection import AdmissionProjection
from feedbax.validity.environment import InstalledInventory, read_environment
from feedbax.persistence.evidence import walk_evidence
from feedbax.validity.registry import snapshot_registry
from feedbax.validity.source import RequestSources, SourceCatalog, admission_source_catalog

if TYPE_CHECKING:
    from feedbax.host.protocol import ReusePolicy
    from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.validity.kept import KeptValidity


def reuse_disposition(
    validity: ReceiptValidity, policy: ReusePolicy, *, quick: Callable[[], bool], long: Callable[[], bool],
) -> Literal["reuse", "execute", "explicit_run", "unconfirmed"]:
    if validity.state == "current":
        return "reuse"
    if policy == "unconfirmed" and long():
        return "unconfirmed"
    if policy == "automatic" and not quick():
        return "explicit_run"
    return "execute"


class ProjectValidity:
    """One lock and registry observation, shared across a saved Plan or admission."""

    def __init__(
        self, root: Path, registries: ApplicationRegistryBundle | AdmissionProjection, kept: KeptValidity | None = None,
    ):
        self.root = root
        self.registries = registries
        self.kept = kept

    def refresh(self) -> ProjectValidity:
        return type(self)(self.root, self.registries, self.kept)

    @cached_property
    def projection(self) -> AdmissionProjection:
        if isinstance(self.registries, AdmissionProjection):
            return self.registries
        return AdmissionProjection.capture(self._catalog.roots, tuple(self._registry.values()), self._owners)

    @cached_property
    def _owners(self) -> dict[str, str]:
        assert not isinstance(self.registries, AdmissionProjection)
        return {
            source.package: distribution
            for source in self.registries.package_sources
            if (distribution := canonicalize_name(source.distribution)) != "feedbax"
        }

    @cached_property
    def _registry(self):
        entries = (
            self.registries.registry if isinstance(self.registries, AdmissionProjection)
            else snapshot_registry(self.registries, self._catalog)
        )
        return {
            (binding.family, binding.requested_key): binding
            for binding in entries
        }

    @cached_property
    def _catalog(self):
        if isinstance(self.registries, AdmissionProjection):
            return SourceCatalog(self.registries.roots)
        return admission_source_catalog(self.root, self._owners)

    @cached_property
    def _sources(self) -> SourceCatalog:
        return self._catalog

    @property
    def sources(self) -> SourceCatalog:
        return self._sources

    @cached_property
    def environment_key(self) -> Hashable:
        """What a decision reads of the registry and the environment."""
        return tuple(sorted(self._registry.items())), tuple(sorted(self._environment.items()))

    @cached_property
    def kept_environment(self) -> int:
        """Bring the kept decisions up to date with this observation, once, and name its registry and environment."""
        assert self.kept is not None
        return self.kept.begin(self)

    @cached_property
    def _environment(self):
        installed = (
            InstalledInventory([str(path) for path in self.registries.search_paths]).versions()
            if isinstance(self.registries, AdmissionProjection) else None
        )
        return read_environment(self.root, installed=installed).versions

    def inspect(
        self, view: SuccessView, published: PublishedSuccess, *,
        origins: Mapping[str, ContentObjectRef | ExcludedProduct] | None = None,
        checkpoint_differences: Sequence[InputDifference] = (),
    ) -> ReceiptValidity:
        from feedbax.result_accounts import ResultView

        def decide(catalog: SourceCatalog) -> ReceiptValidity:
            receipt = published.receipt
            inputs = (*checkpoint_differences, *current_input_differences(view, receipt, origins=origins))
            if receipt.evidence is None:
                return decide_validity(published.ref, notice=VersionNotice(traced=False), input_differences=inputs)
            notice, files = observe_differences(
                receipt_traces(view, receipt), catalog=catalog, registry=self._registry,
                environment=self._environment, read_object=view.read_source,
            )
            return decide_validity(published.ref, notice=notice, input_differences=inputs, file_differences=files)

        with phases.attributed("validity"):
            if self.kept is None or not isinstance(view, ResultView):
                return decide(self._sources)
            return self.kept.inspect(
                self, view, published, origins=origins, checkpoint_differences=checkpoint_differences, decide=decide,
            )


class RequestValidity(ProjectValidity):
    """A Service request's observation, which looks at each source file once."""

    @cached_property
    def _sources(self) -> SourceCatalog:
        return RequestSources(self._catalog)


def receipt_traces(view: SuccessView, receipt: Success) -> tuple[CodeTrace, ...]:
    return tuple(evidence.trace for evidence in _receipt_evidence(view, receipt))


def _receipt_evidence(view: SuccessView, receipt: Success) -> Iterator[ReceiptEvidence]:
    evidence = view.read_result_evidence(receipt)
    if evidence is not None:
        yield evidence
        yield from walk_evidence(
            evidence.trace.prefixes, view.read_execution_evidence, lambda prefix: prefix.trace.prefixes,
        )


def _took_longer(receipt: Success, duration: timedelta, view: SuccessView) -> bool:
    elapsed = timedelta()
    for evidence in _receipt_evidence(view, receipt):
        elapsed += evidence.provenance.ended_at - evidence.provenance.started_at
        if elapsed > duration:
            return True
    return False


def is_quick(receipt: Success, duration: timedelta, view: SuccessView) -> bool:
    """Whether the attempt of ``receipt`` is known to have taken at most ``duration``."""
    return receipt.evidence is not None and not _took_longer(receipt, duration, view)


def request_kind(request: str) -> str:
    """The kind of step a request id was made for: ``train``, ``evaluate``, ``analyze``, ..."""
    return request.partition(":")[0]


def is_long(kind: str, receipt: Success | None, duration: timedelta, view: SuccessView) -> bool:
    """Whether a run of ``kind`` whose last success is ``receipt`` starts only when named or confirmed: a Train, or a
    run whose last successful attempt took more than ``duration``. A run with no known duration is not long."""
    return kind == "train" or (receipt is not None and receipt.evidence is not None
                               and _took_longer(receipt, duration, view))


def current_input_differences(
    view: SuccessView, receipt: Success, *,
    origins: Mapping[str, ContentObjectRef | ExcludedProduct] | None = None,
    authenticate_origins: bool = False,
) -> tuple[InputDifference, ...]:
    from feedbax.persistence.metric_exclusion import exclusion_objects

    decoded = view.read_request(receipt.request)
    differences = []
    for role, members in decoded.inputs.items():
        previous = {item.key: item for item in receipt.inputs[role]}
        for member in members:
            reference = member.reference
            bound = previous.get(member.key)
            matched = origins.get(reference.request_id) if origins is not None and isinstance(reference, ProductRef) else None
            if isinstance(matched, ExcludedProduct):
                assert isinstance(reference, ProductRef)
                exclusion_objects(view.store, matched, reference.request_id)
                if bound is not None:
                    differences.append(InputDifference(role=role, member=member.key, before=bound.content, after=None))
                continue
            if bound is None:
                if isinstance(matched, ContentObjectRef):
                    content = view.resolve(decoded, member, matched).content
                    differences.append(InputDifference(role=role, member=member.key, before=None, after=content))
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
            if not authenticate_origins and bound.selection is not None and bound.selection.receipt == origin:
                continue

            content: ContentRef | None = None
            descriptor = None
            if origin is None and bound.evaluation_subject is not None:
                terminal = view.terminal_train_subject(reference.request_id)
                if terminal is not None:
                    content = terminal.model.content
            elif origin is not None:
                if authenticate_origins:
                    selected = view.resolve(decoded, member, origin)
                    content, descriptor = selected.content, selected.descriptor
                else:
                    try:
                        producer = view.read_receipt(origin)
                        product, _ = select_bound_product(decoded, reference, producer)
                        content, descriptor = product.recorded, product.descriptor
                    except (KeyError, OSError, ValueError):
                        pass
            if bound.evaluation_subject is not None:
                value = EvaluationSubjectValue.model_validate(bound.descriptor)
                if content is not None and value.matches_terminal_model(content):
                    continue
            elif (content, descriptor) == (bound.content, bound.descriptor):
                continue
            differences.append(InputDifference(role=role, member=member.key, before=bound.content, after=content))
    return tuple(differences)
