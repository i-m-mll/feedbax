"""Result addresses, ``[card/]element[@row][:label=name,...]``, resolved by element key with the card as a qualifier.

A card is a step, addressed by its key. An element is addressed by its path of keys: a key the card holds, then the
key of each composite it passes through (``first/summarize``). A key a card holds at its top level is held by one
family of the Analysis documents that steps run (a root and the documents based on it), so that key alone finds the
card; a key inside a composite is reached only through its composite. A card qualifier that no longer holds the
element still resolves when exactly one card holds it.

The selector after the first ``:`` names requests and rows by what they are, never by digest: a mapped request by
its label values, by name, and a row by its coordinates (an axis's value id, its drawn value, or an input axis's member
key). A pair matches when either holds it; the pairs written may be fewer than the request or row holds. A value runs
from the first ``=`` to the next ``,``, so it may hold ``/``, ``=`` and ``--``. Without a selector an address names every
request of the element. ``@row`` names a row by its exact id.

An address's first key, when it is a step, is the card, and the rest of the path is the element's; a bare step name
names the step, and no card is composed to learn it. Otherwise the whole path is the element's, unless no card holds its
first key: then that key is a card qualifier that no longer names a step.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
import re

from pydantic import JsonValue

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA as ANALYSIS_SCHEMA, ELEMENT_FAMILIES as ELEMENT_FAMILIES
from feedbax.contracts.project import Document, DocumentReference, Project, base_chain
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic, compose_document, compose_step
from feedbax.contracts.project_sweep import SweepCoordinate, coordinate_text
from feedbax.contracts.stored_regions import StoredRegionResolver

_KEY = r"[A-Za-z0-9_][A-Za-z0-9_-]*"
_ROW = r"[A-Za-z0-9_][A-Za-z0-9_=-]*"
_HEAD = re.compile(rf"^(?P<path>{_KEY}(?:/{_KEY})*)(?:@(?P<row>{_ROW}))?$")
_PAIR = re.compile(rf"^(?P<label>{_KEY})=(?P<value>[^,]+)$")
_GENERATED = re.compile(r"value-[0-9a-f]{64}")

type Labels = tuple[tuple[str, str], ...]
"""Label or axis values by name, in the order written."""


def parse_labels(text: str) -> Labels:
    """The ``label=value`` pairs of a member id or an address's selector."""
    pairs = []
    for pair in text.split(",") if text else ():
        match = _PAIR.match(pair)
        if match is None:
            raise ValueError(f"{pair!r} is not of the form label=value")
        pairs.append((match["label"], match["value"]))
    return tuple(pairs)


def format_labels(labels: Labels) -> str:
    return ",".join(f"{label}={name}" for label, name in labels)


def selects(selector: Labels, names: Mapping[str, Collection[str]]) -> bool:
    """Whether what has ``names`` (each label's or axis's accepted values) is what ``selector`` names."""
    return all(value in names.get(label, ()) for label, value in selector)


def row_names(
    axis_keys: Mapping[str, str], coordinates: Mapping[str, SweepCoordinate],
) -> dict[str, set[str]]:
    """Each axis of a row and the values a selector may name it by: its key, value id and drawn value."""
    names: dict[str, set[str]] = {axis: {key} for axis, key in axis_keys.items()}
    for axis, coordinate in coordinates.items():
        names.setdefault(axis, set()).update((coordinate.value_id, coordinate_text(coordinate)))
    return names


def plain_row(row: str) -> bool:
    """Whether ``@row`` reads plainly: the row's id holds no digest."""
    return "==" not in row and not _GENERATED.search(row)


def row_selector(
    row: str, axis_keys: Mapping[str, str], coordinates: Mapping[str, SweepCoordinate],
) -> Labels | None:
    """The selector that names a row whose id is not plain (it holds a digest), or None when ``@row`` reads plainly."""
    if plain_row(row):
        return None
    return tuple(
        (axis, coordinate_text(coordinates[axis]) if _GENERATED.fullmatch(key) and axis in coordinates else key)
        for axis, key in sorted(axis_keys.items())
    )


@dataclass(frozen=True)
class ResultAddress:
    """An authored address: a path of keys, which a card's key may head (`ElementHolders.resolve`)."""

    path: tuple[str, ...]
    row: str | None = None
    labels: Labels = ()

    @classmethod
    def parse(cls, text: str) -> ResultAddress:
        head, separator, selector = text.partition(":")
        match = _HEAD.match(head)
        try:
            if match is None:
                raise ValueError(text)
            return cls(tuple(match["path"].split("/")), match["row"], parse_labels(selector) if separator else ())
        except ValueError:
            raise ValueError(
                f"{text!r} is not an address of the form [card/]element[@row][:label=value,...]"
            ) from None


@dataclass(frozen=True)
class ResultTarget:
    """A resolved address: every result of ``card``, or of its element ``element``, at ``row`` when given."""

    card: str
    element: str | None = None
    row: str | None = None
    labels: Labels = ()

    def __str__(self) -> str:
        address = self.card if self.element is None else f"{self.card}/{self.element}"
        address = address if self.row is None else f"{address}@{self.row}"
        return f"{address}:{format_labels(self.labels)}" if self.labels else address


@dataclass(frozen=True)
class AddressProblem:
    detail: str
    missing_subject: str | None = None


def analysis_elements(payload: JsonValue) -> dict[str, JsonValue]:
    """The operation and figure members of an Analysis payload."""
    if not isinstance(payload, dict):
        return {}
    return {
        key: member for family in ELEMENT_FAMILIES
        if isinstance(members := payload.get(family), dict) for key, member in members.items()
    }


def payload_elements(payload: JsonValue) -> frozenset[str]:
    return frozenset(analysis_elements(payload))


def authored_analysis_payload(
    project: Project, card: str, *, regions: StoredRegionResolver | None = None,
) -> JsonValue:
    template = compose_step(project, card, readers=BaseReaders(stored_regions=regions))
    if isinstance(template, ProjectDiagnostic):
        return None
    try:
        return template.authored_payload()
    except ValueError:
        return None


@dataclass(frozen=True)
class ElementHolders:
    """Which card holds which element, read lazily from each Analyze card's composed payload. Each use of a card asks
    ``elements_of``, which keeps what it learns."""

    cards: tuple[str, ...]
    elements_of: Callable[[str], frozenset[str]]

    def held(self, card: str) -> frozenset[str]:
        return self.elements_of(card) if card in self.cards else frozenset()

    def holders(self, element: str) -> tuple[str, ...]:
        return tuple(card for card in self.cards if element in self.held(card))

    def card_of(self, card: str | None, element: str) -> str | AddressProblem:
        """The card ``card`` when it holds the first key of the path ``element``, else the one card that does."""
        head = element.split("/", 1)[0]
        if card is not None and head in self.held(card):
            return card
        match self.holders(head):
            case (holder,):
                return holder
            case ():
                return AddressProblem(f"No card holds {element!r}.", missing_subject=element)
            case holders:
                return AddressProblem(f"{element!r} is held by {', '.join(holders)}; qualify it by its card.")

    def resolve(self, address: ResultAddress, steps: Iterable[str]) -> ResultTarget | AddressProblem:
        """A path headed by a step is that step's, and a bare step name is the step: an element of the same name, of
        that step or of another card, is reached as ``card/name``, so naming a step composes no card. Any other path is
        an element's, found by its first key, unless no card holds that key and the path goes on: then the key is a card
        qualifier that no longer names a step."""
        head, *rest = address.path
        if head in set(steps):
            if not rest:
                return ResultTarget(head, row=address.row, labels=address.labels)
            qualifier, element = head, "/".join(rest)
        elif rest and not self.holders(head):
            qualifier, element = head, "/".join(rest)
        else:
            qualifier, element = None, "/".join(address.path)
        card = self.card_of(qualifier, element)
        return card if isinstance(card, AddressProblem) else ResultTarget(card, element, address.row, address.labels)


def project_holders(project: Project, *, regions: StoredRegionResolver | None = None) -> ElementHolders:
    """The element holders of ``project``'s Analyze cards, composed without external readers."""
    return ElementHolders(
        analyze_cards(project),
        cache(lambda card: payload_elements(authored_analysis_payload(project, card, regions=regions))),
    )


def analyze_cards(project: Project) -> tuple[str, ...]:
    return tuple(sorted(name for name, step in project.steps.items() if step.kind == "analyze"))


@dataclass(frozen=True)
class SharedKey:
    """An element key in ``document``'s ``family`` section, held first by the unrelated family rooted at ``holder``."""

    element: str
    family: str
    document: str
    holder: str


def shared_element_keys(project: Project, *, regions: StoredRegionResolver | None = None) -> tuple[SharedKey, ...]:
    """Each Analysis document holding a key that an unrelated family holds first, families taken by root name.

    Only the keys a card holds at its top level name a result alone, so a family takes part only when an Analyze
    step's ``base`` names one of its documents; a document only placed as a composite, or packaged, holds no result.
    Which documents steps name is read from their bases, composing no step."""
    run = {
        base_chain(project.documents, step.base.document)[-1] for step in project.steps.values()
        if step.kind == "analyze" and isinstance(step.base, DocumentReference) and not step.base.unresolved
        and step.base.document in project.documents
    }
    families: dict[str, list[tuple[str, dict[str, str]]]] = {}
    for name in sorted(project.documents):
        if project.documents[name].schema_id != ANALYSIS_SCHEMA or base_chain(project.documents, name)[-1] not in run:
            continue
        document = compose_document(project.documents.get, name, regions=regions)
        if isinstance(document, ProjectDiagnostic) or not isinstance(payload := document.payload, dict):
            continue
        keys = {
            key: family for family in ELEMENT_FAMILIES
            if isinstance(members := payload.get(family), dict) for key in members
        }
        families.setdefault(base_chain(project.documents, name)[-1], []).append((name, keys))
    owner: dict[str, str] = {}
    shared = []
    for root in sorted(families):
        for name, keys in families[root]:
            shared.extend(
                SharedKey(key, family, name, owner[key])
                for key, family in sorted(keys.items()) if owner.get(key, root) != root
            )
        for _, keys in families[root]:
            for key in keys:
                owner.setdefault(key, root)
    return tuple(shared)


def family_documents(documents: Mapping[str, Document], name: str) -> tuple[str, ...]:
    """The documents sharing ``name``'s root: ``name``'s family."""
    root = base_chain(documents, name)[-1]
    return tuple(sorted(other for other in documents if base_chain(documents, other)[-1] == root))
