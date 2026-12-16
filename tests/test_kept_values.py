"""A kept file holds each shared value once and exactly the entries last written, whoever else writes it and whenever a
writer ends."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys

import pytest

from feedbax import kept_values
from feedbax.contracts.base import SharedModel, StrictModel
from feedbax.kept_values import KeptValues
from tests.support.hang import HANG_SECONDS
from tests.support.kept_values import kept_groups


class _Port(SharedModel):
    label: str
    names: dict[str, str]


class _Open(StrictModel):
    names: dict[str, str]


@dataclass(frozen=True)
class _Row:
    number: int
    port: _Port
    open: _Open | None = None
    trials: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class _Composition:
    """Compared by identity, as a step's composition is in the stamps of its entries."""

    name: str
    state: dict[str, int] = field(default_factory=dict)


def _port(label: str) -> _Port:
    return _Port(label=label, names={str(number): f"{label} {number}" for number in range(200)})


def _unknown(_value: object) -> None:
    return None


def _write(kept: KeptValues, groups, families=None) -> int:
    return kept.write(groups, _unknown, families)


def _read(folder: Path, family: str):
    return KeptValues(folder).read(family, {}.__getitem__)


def test_entries_that_share_a_value_keep_it_once_and_the_last_to_go_takes_it(tmp_path):
    """Caught: a value is written for each entry or step that holds it, or stays once none does."""
    kept, port, trials = KeptValues(tmp_path / "kept"), _port("States"), tuple(f"trial-{number}" for number in range(200))
    one = _write(kept, {"a": {0: _Row(0, port, trials=trials)}})
    rows = {number: _Row(number, _port("States"), trials=tuple(list(trials))) for number in range(8)}
    assert _write(kept, {"b": rows}) < one / 2
    assert _read(tmp_path / "kept", "b") == rows
    assert kept_groups(tmp_path)["'b'"] == {repr(number) for number in rows}
    _write(kept, {"a": {}, "b": {}})
    assert kept_groups(tmp_path) == {}


def test_a_write_leaves_exactly_the_entries_of_the_families_it_names(tmp_path):
    """Caught: an entry of a row or a step that is gone stays, so the file grows with every rename."""
    kept = KeptValues(tmp_path / "kept")
    for number in range(6):
        rows = {f"{number}-{row}": _Row(row, _port(f"{number}")) for row in range(3)}
        _write(kept, {f"step-{number}": rows, "still": rows}, {f"step-{number}", "still"})
        assert kept_groups(tmp_path) == {
            repr(family): frozenset(map(repr, rows)) for family in (f"step-{number}", "still")
        }


def test_what_is_written_as_it_was_read_writes_nothing(tmp_path):
    """Caught: a process that computed nothing writes its entries again."""
    _write(KeptValues(tmp_path / "kept"), {"a": {number: _Row(number, _port("States")) for number in range(4)}})
    later = KeptValues(tmp_path / "kept")
    entries = later.read("a", {}.__getitem__)
    assert later.holds("a", entries)
    assert _write(later, {"a": entries}, {"a"}) == 0
    changed = entries | {3: _Row(3, entries[0].port, trials=("added",))}
    assert not later.holds("a", changed)
    assert 0 < _write(later, {"a": changed}) < 400


def test_a_value_that_can_change_is_never_kept_by_its_content(tmp_path):
    """Caught: two entries share one stored copy of a value that one of them then changes."""
    writer = kept_values._Writer(set(), _unknown)
    for value in (_Open(names={}), {"a": "b"}, ["a"]):
        with pytest.raises(TypeError, match="can change"):
            writer.name(value)
    opened = _Open(names={str(number): "x" * 20 for number in range(200)})
    kept = KeptValues(tmp_path / "kept")
    _write(kept, {"a": {0: _Row(0, _port("States"), opened)}})
    opened.names["0"] = "changed"
    _write(kept, {"b": {0: _Row(0, _port("States"), opened)}})
    assert _read(tmp_path / "kept", "a")[0].open.names["0"] == "x" * 20
    assert _read(tmp_path / "kept", "b")[0].open.names["0"] == "changed"


def test_a_value_compared_by_identity_is_one_object_in_its_group_whatever_its_size(tmp_path):
    """Caught: a step's composition read as two objects, so its rows' stamps match nothing and it compiles again."""
    composed = _Composition("small")
    _write(KeptValues(tmp_path / "kept"), {"a": {"composition": (composed,), "row": (composed, 1)}})
    found = _read(tmp_path / "kept", "a")
    assert found["row"][0] is found["composition"][0]


def test_two_processes_that_write_one_file_leave_it_whole(tmp_path):
    """Caught: a writer names a value that another writer's edit has since removed, or counts it as still its own."""
    first, second = KeptValues(tmp_path / "kept"), KeptValues(tmp_path / "kept")
    shared = _port("Shared")
    _write(first, {"a": {0: _Row(0, shared)}})
    _write(second, {"a": {0: _Row(0, _port("Other"))}})
    assert not first.holds("a", {0: _Row(0, shared)})
    _write(first, {"b": {0: _Row(1, shared)}})
    assert _read(tmp_path / "kept", "b") == {0: _Row(1, shared)}

    def between() -> None:
        """What the other process writes after this one pickled against what the file held."""
        _write(second, {"b": {}})

    first.write({"c": {0: _Row(2, shared)}, "d": {0: _Row(3, shared)}}, _unknown, pause=between)
    assert _read(tmp_path / "kept", "c") == {0: _Row(2, shared)}
    assert kept_groups(tmp_path).keys() == {"'a'", "'c'", "'d'"}


_ENDS = """
import os, sys
from pathlib import Path
from feedbax import kept_values
from tests.test_kept_values import _Row, _port, _write

written = kept_values._written
def ends(*arguments):
    written(*arguments)
    os._exit(9)
kept_values._written = ends
_write(kept_values.KeptValues(Path(sys.argv[1])), {"a": {0: _Row(1, _port("Later"))}, "b": {0: _Row(2, _port("Later"))}})
"""


@pytest.mark.real_process("A process must end inside a write for its transaction to be left to the next one.")
def test_a_process_that_ends_inside_a_write_leaves_what_was_there(tmp_path):
    """Caught: half a write is read by the next backend, or the file it left cannot be written again."""
    earlier = {0: _Row(0, _port("Earlier"))}
    _write(KeptValues(tmp_path / "kept"), {"a": earlier})
    ended = subprocess.run(
        [sys.executable, "-c", _ENDS, str(tmp_path / "kept")], cwd=Path(__file__).parents[1],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1])}, timeout=HANG_SECONDS,
    )
    assert ended.returncode == 9
    assert _read(tmp_path / "kept", "a") == earlier
    later = KeptValues(tmp_path / "kept")
    _write(later, {"b": {0: _Row(2, _port("Later"))}})
    assert kept_groups(tmp_path).keys() == {"'a'", "'b'"}


@pytest.mark.parametrize("loss", ["removed", "damaged"])
def test_a_file_removed_or_damaged_under_a_running_process_is_written_whole_again(loss, tmp_path, caplog):
    """Caught: a backend goes on counting on values a cache collection removed, or fails on a damaged file for good."""
    kept, entries = KeptValues(tmp_path / "kept"), {0: _Row(0, _port("States"))}
    _write(kept, {"a": entries})
    for path in sorted((tmp_path / "kept").iterdir()):
        path.unlink() if loss == "removed" else path.write_bytes(b"damaged" * 1000)
    if loss == "damaged":
        assert KeptValues(tmp_path / "kept").read("a", {}.__getitem__) == {}
        assert "cannot be used" in caplog.text
    _write(kept, {"a": entries, "b": entries})
    assert _read(tmp_path / "kept", "a") == _read(tmp_path / "kept", "b") == entries
