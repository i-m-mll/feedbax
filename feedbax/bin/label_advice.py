"""Find step labels and group names that repeat what their group, their siblings or their own values already say."""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from feedbax.contracts.project import Project, Step, group_text, step_text
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_sweep import ListedAxis, NamedAxis
from feedbax.contracts.store_check import RedundantLabelAdvice


type _Tokens = tuple[str, ...]
type _Path = tuple[str, ...]
type _Rule = Literal["group_name", "shared_phrase", "own_value", "duplicate", "value_label"]

_SHARED = 3
_NUMERAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SEGMENT = re.compile(r",(?=\s)|[()]")
_UNREAD = frozenset({"label", "note", "group"})


def _bare(piece: str) -> str:
    start, end = 0, len(piece)
    while start < end and unicodedata.category(piece[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(piece[end - 1]).startswith("P"):
        end -= 1
    return piece[start:end]


def _tokens(text: str) -> _Tokens:
    return tuple(token for piece in text.split() if (token := _bare(piece).casefold()))


def _contains(tokens: _Tokens, run: _Tokens) -> bool:
    width = len(run)
    return width > 0 and any(tokens[start:start + width] == run for start in range(len(tokens) - width + 1))


def _qualifiers(text: str) -> list[_Tokens]:
    """The segments after the first, as tokens; a segment with no tokens is not one."""
    segments = [tokens for part in _SEGMENT.split(text) if (tokens := _tokens(part))]
    return list(dict.fromkeys(segments[1:]))


def _quoted(texts: list[str]) -> str:
    return ", ".join(f'"{text}"' for text in texts)


@dataclass(frozen=True)
class _Label:
    """A step's label or a child group's name, as one of its group's labels; ``member`` is the step it is reported on."""

    text: str
    member: str
    path: str
    tokens: _Tokens = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _tokens(self.text))


@dataclass
class _Group:
    labels: list[_Label] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)


def _groups(project: Project) -> dict[_Path, _Group]:
    """Every group at every depth, the top level first and then in the order their steps appear."""
    groups: dict[_Path, _Group] = {(): _Group()}
    for key, step in project.steps.items():
        path = tuple(step.group)
        for depth in range(1, len(path) + 1):
            if path[:depth] not in groups:
                groups[path[:depth]] = _Group()
                groups[path[:depth - 1]].labels.append(_Label(path[depth - 1], key, f"/group/{depth - 1}"))
        groups[path].labels.append(_Label(step.label, key, "/label"))
        groups[path].steps.append(key)
    return groups


def _heading(path: _Path) -> str:
    return group_text(path) if path else "Top level"


def _advice(rule: _Rule, path: _Path, found: list[_Label], detail: str) -> RedundantLabelAdvice:
    return RedundantLabelAdvice(
        code="redundant_label", rule=rule, address=f"steps/{found[0].member}.json", path=found[0].path, group=path,
        members=tuple(dict.fromkeys(label.member for label in found)), detail=detail,
    )


def _group_name(path: _Path, group: _Group) -> Iterator[RedundantLabelAdvice]:
    names = [(name, _tokens(name)) for name in dict.fromkeys(path)]
    found = [label for label in group.labels if any(_contains(label.tokens, tokens) for _, tokens in names)]
    if not found:
        return
    repeated = [name for name, tokens in names if any(_contains(label.tokens, tokens) for label in found)]
    count = f"{len(found)} label{'s' if len(found) > 1 else ''} repeat{'' if len(found) > 1 else 's'}"
    yield _advice("group_name", path, found, (
        f"{_heading(path)}: {count} a group's name ({_quoted(repeated)}): {_quoted([label.text for label in found])}. "
        "The group's frame already says it."
    ))


def _suggestion(path: _Path, group: _Group, sharers: int) -> str:
    if path and 2 * sharers > len(group.labels):
        return "It belongs in the group's name."
    return f"Consider a group inside {path[-1]} named for it." if path else "Consider a group named for it."


def _shared_phrase(path: _Path, group: _Group) -> Iterator[RedundantLabelAdvice]:
    leading: dict[str, list[_Label]] = {}
    trailing: dict[_Tokens, list[_Label]] = {}
    for label in group.labels:
        if label.tokens:
            leading.setdefault(label.tokens[0], []).append(label)
        for qualifier in _qualifiers(label.text):
            trailing.setdefault(qualifier, []).append(label)
    total = len(group.labels)
    for found in leading.values():
        if len(found) < _SHARED:
            continue
        width = 1
        while all(len(label.tokens) > width and label.tokens[width] == found[0].tokens[width] for label in found):
            width += 1
        phrase = " ".join(found[0].text.split()[:width])
        yield _advice("shared_phrase", path, found, (
            f"{_heading(path)}: {len(found)} of {total} labels begin \"{_bare(phrase)}\": "
            f"{_quoted([label.text for label in found])}. {_suggestion(path, group, len(found))}"
        ))
    for qualifier, found in trailing.items():
        if len(found) < _SHARED:
            continue
        yield _advice("shared_phrase", path, found, (
            f"{_heading(path)}: {len(found)} of {total} labels share the qualifier \"{' '.join(qualifier)}\": "
            f"{_quoted([label.text for label in found])}. {_suggestion(path, group, len(found))}"
        ))


def _duplicate(path: _Path, group: _Group) -> Iterator[RedundantLabelAdvice]:
    same: dict[_Tokens, list[_Label]] = {}
    for label in group.labels:
        if label.path == "/label":
            same.setdefault(label.tokens, []).append(label)
    for found in same.values():
        if len(found) > 1:
            yield _advice("duplicate", path, found, f'{_heading(path)}: {len(found)} steps are labelled "{found[0].text}".')


def _numbers(value: object, at: str | None = None) -> Iterator[tuple[float, str | None]]:
    """Every number in a stored value, with the name of the field it is written in."""
    match value:
        case bool() | None | str():
            return
        case int() | float():
            yield float(value), at
        case dict():
            for key, child in value.items():
                yield from _numbers(child, at if key in ("value", "values") else key)
        case list():
            for child in value:
                yield from _numbers(child, at)


def _value_labels(step: Step) -> list[str]:
    """The labels of the values the step's own axes write: a named value's label, a listed axis's text values."""
    labels: list[str] = []
    for axis in (step.sweep.axes.values() if step.sweep is not None else ()):
        match axis:
            case NamedAxis(values=values):
                labels += [value.label for value in values.values() if value is not None and value.label]
            case ListedAxis(values=values):
                labels += [value for value in values if isinstance(value, str)]
    return labels


def _own_value(key: str, step: Step) -> Iterator[RedundantLabelAdvice]:
    tokens = _tokens(step.label)
    stated = {tokens, *_qualifiers(step.label)}
    found = [text for text in dict.fromkeys(_value_labels(step)) if (value := _tokens(text)) and value in stated]
    numerals = [float(token) for token in tokens if _NUMERAL.fullmatch(token)]
    if numerals:
        stored = step.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        written: dict[float, str | None] = {}
        for name, value in stored.items():
            if name not in _UNREAD:
                for number, at in _numbers(value, name):
                    written.setdefault(number, at)
        found += [f"{written[number]} {number:g}" for number in dict.fromkeys(numerals) if number in written]
    if found:
        yield _advice("own_value", tuple(step.group), [_Label(step.label, key, "/label")], (
            f"{step_text(step.group, step.label)} states a value of its own ({', '.join(found)}). "
            "A label names the stage, not a value."
        ))


def _value_label(key: str, step: Step) -> Iterator[RedundantLabelAdvice]:
    label = _tokens(step.label)
    for name, axis in (step.sweep.axes.items() if step.sweep is not None else ()):
        if not isinstance(axis, NamedAxis):
            continue
        repeated = (label, _tokens(axis.label)) if axis.label else (label,)
        found = [
            value.label for value in axis.values.values()
            if value is not None and value.label and any(_contains(_tokens(value.label), run) for run in repeated)
        ]
        if found:
            whose = "the axis's or the step's label" if axis.label else "the step's label"
            yield _advice("value_label", tuple(step.group), [_Label(step.label, key, pointer(("sweep", "axes", name)))], (
                f"{step_text(step.group, step.label)}: values of {axis.label or name} repeat {whose}: {_quoted(found)}. "
                "A value is labelled with the value alone."
            ))


def redundant_label_advice(project: Project) -> tuple[RedundantLabelAdvice, ...]:
    """Labels that repeat their group's name, a phrase most of their siblings share, a value of their own step, or
    another step's label in their group, and axis values that repeat their axis's or step's label. Reads only authored
    labels and each step's own sweep: it composes no step."""
    advice: list[RedundantLabelAdvice] = []
    for path, group in _groups(project).items():
        advice += [*_group_name(path, group), *_shared_phrase(path, group), *_duplicate(path, group)]
        for key in group.steps:
            advice += [*_own_value(key, project.steps[key]), *_value_label(key, project.steps[key])]
    return tuple(advice)
