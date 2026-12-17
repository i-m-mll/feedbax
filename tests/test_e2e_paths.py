"""Every path the browser specs and the page's tests write names a route the Studio they drive serves.

A spec that asks for a route the backend no longer serves fails only once a browser runs it, often while seeding, and a
page test's fake server that answers a moved path tests nothing. So this reads the paths from the source of `web/e2e`
and of `web/src/**/*.test.ts(x)` and matches each against the routes of the app the specs run: Studio's served app,
whose routes include each operation of the generated contract, with the probe routes the spec backends add and the
page's static files. A path is a string or template literal holding `/api/`, joined with what is added to it, where
each operand or substitution stands for one segment; the end of a path a fake server tests with `pathname.endsWith`;
or a `**/` glob. Where the call names the method (`request.get(path)`, `fetch(path, { method })`), the route must
answer it, and a success status asserted on the answer of a path bound to a name must be the one the route answers.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from fastapi import FastAPI
from starlette.routing import Route

from feedbax.web import reads
from scripts.generate_studio_contracts import served_app
from web.e2e.studio.fixtures.abort_probe_backend import register_probe
from web.e2e.studio.fixtures.read_order_backend import hold_reads

WEB = Path(__file__).resolve().parents[1] / "web"
HOLE = "\0"


@dataclass(frozen=True)
class Token:
    kind: str  # "string", "regex", "name", "punct"
    text: str
    line: int
    parts: tuple[str, ...] = ()  # a string's text, a hole between each pair


_PUNCT = re.compile(r"=>|\.\.\.|\?\.|[=!]==?|&&|\|\||\?\?|[-+*/%<>&|^!~?:;,.(){}\[\]=@#]")
_NAME = re.compile(r"[A-Za-z_$][\w$]*|\d[\w.]*")
_REGEX_AFTER = set("(,=:[!&|?{};+-*%~^") | {"=>", "&&", "||", "??", "===", "!==", "==", "!=", "return", "typeof"}


def tokens(source: str) -> list[Token]:
    """The tokens of TypeScript ``source``, without comments; a template literal's substitutions are left as holes."""
    out: list[Token] = []
    i, line, n = 0, 1, len(source)

    def string(i: int, quote: str) -> tuple[int, tuple[str, ...]]:
        parts, text = [], []
        i += 1
        while True:
            if i >= n:
                raise SyntaxError(f"unterminated string at line {line}")
            c = source[i]
            if c == "\\":
                text.append(source[i + 1])
                i += 2
            elif c == quote:
                parts.append("".join(text))
                return i + 1, tuple(parts)
            elif quote == "`" and source.startswith("${", i):
                parts.append("".join(text))
                text = []
                i = substitution(i + 2)
            else:
                text.append(c)
                i += 1

    def substitution(i: int) -> int:
        depth = 1
        while depth:
            if i >= n:
                raise SyntaxError(f"unterminated substitution at line {line}")
            c = source[i]
            if c in "'\"`":
                i, _ = string(i, c)
                continue
            depth += {"{": 1, "}": -1}.get(c, 0)
            i += 1
        return i

    while i < n:
        c = source[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif source.startswith("//", i):
            i = source.find("\n", i) if "\n" in source[i:] else n
        elif source.startswith("/*", i):
            end = source.index("*/", i) + 2
            line += source.count("\n", i, end)
            i = end
        elif c in "'\"`":
            start = i
            i, parts = string(i, c)
            out.append(Token("string", source[start:i], line, parts))
            line += source.count("\n", start, i)
        elif c == "/" and source[i + 1] != ">" and (not out or out[-1].text in _REGEX_AFTER):
            j, klass = i + 1, False
            while klass or source[j] != "/":
                if source[j] == "\n":
                    raise SyntaxError(f"unterminated regular expression at line {line}")
                klass = (klass or source[j] == "[") and source[j] != "]"
                j += 2 if source[j] == "\\" else 1
            j += 1
            while j < n and source[j].isalpha():
                j += 1
            out.append(Token("regex", source[i:j], line))
            i = j
        elif m := _NAME.match(source, i):
            out.append(Token("name", m.group(), line))
            i = m.end()
        elif m := _PUNCT.match(source, i):
            out.append(Token("punct", m.group(), line))
            i = m.end()
        else:
            raise SyntaxError(f"unexpected {c!r} at line {line}")
    return out


@dataclass(frozen=True)
class Asked:
    """A path a test writes: its segments, whether it is all of a path or its start or end, the method its call names,
    and the success statuses asserted on its answer, each with its line."""

    where: str
    segments: tuple[str | None, ...]  # None: any one segment
    form: Literal["path", "prefix", "suffix", "glob"]  # glob: `**/` and then segments, any of them `**`
    method: str | None
    statuses: tuple[tuple[int, int], ...]


_ENDS = {",", ")", ";", "]", "}", ":", "?", "===", "!==", "==", "!=", "&&", "||", "??", "=>"}
_DEPTH = {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}


def asked(path: Path) -> Iterator[Asked]:
    found = tokens(path.read_text(encoding="utf-8"))
    for index, token in enumerate(found):
        if token.kind != "string" or found[index - 1].text in {"from", "import"} or (
            found[index - 1].text == "(" and found[index - 2].text in {"import", "mock", "doMock", "importActual"}
        ):
            continue
        written = HOLE.join(token.parts)
        start = index
        while start >= 2 and found[start - 1].text == "+":
            start -= 2
            while start >= 2 and found[start - 1].text == "." and found[start - 2].kind == "name":
                start -= 2
        called = [t.text for t in found[max(0, start - 4):start]]
        if "/api/" in written:
            form = "prefix" if called[-2:] == ["startsWith", "("] else "path"
        elif called[-4:] == ["pathname", ".", "endsWith", "("] and written.startswith("/"):
            form = "suffix"
        elif written.startswith("**/"):
            form = "glob"
        else:
            continue
        text, end, depth, operand = [], start, 0, False
        while end < len(found):
            current = found[end]
            if depth == 0 and current.text in _ENDS:
                break
            depth += _DEPTH.get(current.text, 0)
            if depth < 0:
                break
            if depth == 0 and current.kind == "string":
                text.append(HOLE.join(current.parts))
                operand = False
            elif depth == 0 and current.text == "+":
                operand = False
            elif not operand:
                text.append(HOLE)
                operand = True
            end += 1
        joined = "".join(text).split("?", 1)[0]
        where = f"{path.relative_to(WEB)}:{token.line}"
        if form in ("suffix", "glob"):
            rest = joined.removeprefix("**").strip("/")
        else:
            before, _, rest = joined.partition("/api/")
            if before.strip(HOLE) not in ("", "**"):
                raise AssertionError(f"{where}: {joined!r} is not a path")
            rest = "api/" + rest
        segments = tuple(None if HOLE in part else part for part in rest.split("/"))
        yield Asked(where, segments, form, method(found, start), tuple(statuses(found, start)))


def method(found: list[Token], start: int) -> str | None:
    """The method the call ``found[start]`` is the first argument of names, if it names one."""
    if start < 3 or found[start - 1].text != "(":
        return None
    callee = found[start - 2].text
    if found[start - 3].text == "." and callee in {"get", "post", "put", "patch", "delete"}:
        return callee.upper()
    if callee != "fetch":
        return None
    depth, i = 1, start
    while depth:
        depth += _DEPTH.get(found[i].text, 0)
        if depth == 2 and found[i].text == "method" and found[i + 1].text == ":" and found[i + 2].kind == "string":
            return found[i + 2].parts[0].upper()
        i += 1
    return "GET"


def statuses(found: list[Token], start: int) -> Iterator[tuple[int, int]]:
    """The success statuses asserted on the answer the statement holding ``found[start]`` binds to a name: each
    ``expect(name.status(), ...).toBe(2xx)`` or ``expect((await name).status()).toBe(2xx)`` while the name is in scope."""
    i = start - 1
    while i > 0 and found[i].text not in {";", "const", "let"}:
        i -= 1
    if found[i].text == ";" or found[i + 1].kind != "name" or found[i + 2].text != "=":
        return
    name = found[i + 1].text
    i = start
    while i < len(found) and found[i].text != ";":
        i += 1
    depth = 0
    for j in range(i + 1, len(found) - 3):
        depth += _DEPTH.get(found[j].text, 0) if found[j].text in "{}" else 0
        if depth < 0 or found[j].text in {"const", "let"} and found[j + 1].text == name:
            return
        if found[j].text != name:
            continue
        after = [t.text for t in found[j + 1:j + 5]]
        if after[:3] != [".", "status", "("] and after[:4] != [")", ".", "status", "("]:
            continue
        k = j
        while found[k].text != ";":
            if [t.text for t in found[k:k + 2]] == ["toBe", "("] and found[k + 2].kind == "name" and found[k + 2].text.isdigit():
                status = int(found[k + 2].text)
                if 200 <= status < 300:
                    yield found[k].line, status
                break
            k += 1


@dataclass(frozen=True)
class Served:
    segments: tuple[str, ...]
    methods: frozenset[str]
    status: int


def routes(app: FastAPI) -> list[Served]:
    """The routes of ``app``, and the page's own static files, which a Studio serves at its root."""
    public = WEB / "public"
    return [
        *(
            Served(tuple(route.path.strip("/").split("/")), frozenset(route.methods or ()), getattr(route, "status_code", None) or 200)
            for route in app.routes if isinstance(route, Route) and route.path.startswith("/api/")
        ),
        *(Served(file.relative_to(public).parts, frozenset({"GET"}), 200) for file in public.rglob("*") if file.is_file()),
    ]


def globbed(pattern: tuple[str | None, ...], route: tuple[str, ...]) -> bool:
    """Whether ``route`` ends with what ``pattern`` matches, a ``**`` any run of segments and a parameter any segment."""
    if not pattern:
        return not route
    if pattern[0] == "**":
        return any(globbed(pattern[1:], route[skip:]) for skip in range(len(route) + 1))
    if not route:
        return False
    if route[0].endswith(":path}"):
        return True
    return (pattern[0] is None or pattern[0] == route[0] or route[0].startswith("{")) and globbed(pattern[1:], route[1:])


def matches(path: Asked, route: tuple[str, ...]) -> bool:
    if path.form == "glob":
        return any(globbed(path.segments, route[skip:]) for skip in range(len(route)))
    if path.form == "suffix":
        # The end of a path matches only the literal end of a route: a parameter would match any end.
        return len(path.segments) <= len(route) and all(
            segment is None or segment == served for segment, served in zip(path.segments, route[len(route) - len(path.segments):])
        )
    for position, segment in enumerate(path.segments):
        if position >= len(route):
            return False
        served = route[position]
        if served.endswith(":path}"):
            return True
        if path.form == "prefix" and position == len(path.segments) - 1:
            return segment is None or served.startswith("{") or served.startswith(segment)
        if segment is not None and segment != served and not served.startswith("{"):
            return False
    return path.form == "prefix" or len(path.segments) == len(route)


def problems(paths: list[Asked], served: list[Served]) -> Iterator[str]:
    """What each path asks that no route of ``served`` answers: the path itself, or a status asserted on its answer."""
    for path in paths:
        shown = f"{path.where}: {path.method or 'any'} {'/'.join(s if s is not None else '*' for s in path.segments)}"
        answering = [
            route for route in served
            if matches(path, route.segments) and (path.method is None or path.method in route.methods)
        ]
        if not answering:
            yield shown
        for line, status in path.statuses:
            if status not in {route.status for route in answering}:
                yield f"{shown} is asserted at line {line} to answer {status}, not {sorted({route.status for route in answering})}"


@pytest.fixture
def spec_routes(monkeypatch: pytest.MonkeyPatch) -> list[Served]:
    monkeypatch.setattr(reads, "_in_turn", reads._in_turn)
    app = served_app()
    register_probe(app)
    hold_reads(app)
    return routes(app)


def test_every_test_path_is_served(spec_routes: list[Served]) -> None:
    files = [*sorted((WEB / "e2e").rglob("*.ts")), *sorted((WEB / "src").rglob("*.test.ts")), *sorted((WEB / "src").rglob("*.test.tsx"))]
    paths = [path for file in files for path in asked(file)]
    assert paths and list(problems(paths, spec_routes)) == []
