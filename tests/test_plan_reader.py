"""A reader that holds a revision of a plan is sent what the next one changed, and ends with what a first read gives."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
from pathlib import Path

from fastapi.testclient import TestClient

from feedbax.web.app import create_app
from scripts.compile_memory import number_edit
from tests.support.compile_projects import edited_project
from tests.support.plan_reader import PlanReader
from tests.support.saved_project import save_project

SMALL = (2, 2, 1, 3)
WIDER = (4, 2, 1, 3)
"""The same Train, its first Evaluate and the last Analyze, beside two more Evaluates and their Analyzes."""

URL = "/api/projects/edited"


@contextmanager
def _open(root: Path, size: tuple[int, int, int, int]) -> Iterator[tuple[TestClient, Path, dict[str, Callable[[int], None]]]]:
    project, edits = edited_project(*size)
    folder = save_project(root / "edited", project)
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        yield client, folder, {name: number_edit(folder / file, member) for name, (file, member) in edits.items()}


def _changed(before: dict, after: dict) -> int:
    """The rows of the structure that ``after`` draws otherwise than ``before``, or anew."""
    def rows(drawn: dict) -> dict[str, list]:
        found: dict[str, list] = {}
        for kind, _, lists in drawn["steps"]:
            for name, items in lists.items() if kind == "plan-structure" else ():
                for item in items if name != "map.steps" else ():
                    key = item.get("to_key") or item.get("key") or item.get("at")
                    found.setdefault(json.dumps([key[name] for name in ("variant", "step", "row")]), []).append((name, item))
        return found

    earlier = rows(before)
    return sum(items != earlier.get(run) for run, items in rows(after).items())


def test_an_edit_sends_the_rows_it_changed_whatever_the_rest_of_the_project_and_its_history(tmp_path, monkeypatch):
    """Caught: an edit of one Analyze sends every row of the project again, or of each step compiled or checked again;
    or what it sends grows with the steps beside it or the edits before it."""
    monkeypatch.setenv("FEEDBAX_WEB_DATA_DIR", str(tmp_path / "home"))
    sent = {}
    for name, size, earlier in (("small", SMALL, 0), ("rest of the project", WIDER, 0), ("history", SMALL, 4)):
        with _open(tmp_path / name.replace(" ", "-"), size) as (client, _, edits):
            reader = PlanReader(client, URL)
            reader.read()
            assert reader.rows_sent["plan-structure"] == reader.rows_sent["train-runs"] > 0
            for number in range(earlier):
                edits["evaluate"](number + 1)
                reader.read()
            for edit, save in edits.items():
                before = reader.drawn()
                save(earlier + 1)
                reader.read()
                changed = _changed(before, reader.drawn())
                assert reader.rows_sent == {"plan-structure": changed, "train-runs": changed}, (name, edit)
                assert reader.read_again == 0
                sent.setdefault(edit, {})[name] = changed, reader.bytes_sent
    assert sent["analyze"]["small"][0] == sent["analyze"]["rest of the project"][0]
    assert sent["evaluate"]["small"][0] == sent["evaluate"]["rest of the project"][0]
    for edit, by in sent.items():
        assert by["history"][0] == by["small"][0], edit
        assert by["history"][1] < 1.1 * by["small"][1], edit


def test_a_reader_ends_with_what_a_first_read_gives_whatever_it_held(tmp_path, monkeypatch):
    """Caught: a reader keeps a row an edit changed or ended, lacks one it added or puts them in another order: after
    an edit, its undo, a revision it never read, rows added, reordered and removed, a second reader's reads, or
    when the backend no longer holds what the reader does."""
    monkeypatch.setenv("FEEDBAX_WEB_DATA_DIR", str(tmp_path / "home"))
    with _open(tmp_path / "projects", SMALL) as (client, folder, edits):
        reader, other = PlanReader(client, URL), PlanReader(client, URL)

        def same(*readers: PlanReader) -> None:
            readers[0].read(others=readers[1:])
            first = PlanReader(client, URL)
            first.read()
            for each in readers:
                assert each.drawn() == first.drawn()

        same(reader, other)
        for save in edits.values():
            save(1)
            same(reader, other)
            save(0)
            same(reader, other)
        edits["evaluate"](2)
        other.read()
        edits["analyze"](2)
        other.read()
        edits["train"](2)
        same(reader, other)

        values = json.loads((folder / "steps" / "evaluate-0.json").read_text())["sweep"]["axes"]["mass"]["values"]
        for changed in ([*values, 17.5], [*reversed(values)], values[:1], values):
            response = client.patch(URL, json={"revision": client.post(URL + "/op/readProject", json={}).json()["revision"], "files": [{
                "address": {"kind": "step", "id": "evaluate-0"},
                "patches": [{"op": "replace", "path": "/sweep/axes/mass/values", "value": changed}],
            }]})
            assert response.status_code == 200, response.text
            same(reader, other)

        client.app.state.project_plan._structures.clear()
        edits["evaluate"](3)
        same(reader, other)
