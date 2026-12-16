"""The compile's counting hook and the projects its count tests compile."""

from collections import Counter
import copy
import sys

from pydantic import BaseModel
import pytest

from feedbax.planner.compile_counts import Derivation, counting, distinct_arguments
from feedbax.planner.project_plan import compile_project
from tests.support.incremental_compile import Incremental
from tests.support.compile_projects import BRANCHES, CHAIN, branching, shared_rows
from tests.support.application_registry import application_registries

pytestmark = pytest.mark.count


class _Document(BaseModel):
    values: list[list[int]]


def _derive(document: _Document, scale: int) -> int:
    if scale < 0:
        raise ValueError(scale)
    return sum(map(sum, copy.deepcopy(document.values))) * scale


def test_counts_outermost_copies_and_inputs_by_content_and_leaves_no_observer():
    """Caught: a deep copy counted once per nested value, equal inputs counted apart, or the hook left watching."""
    free = [tool for tool in range(6) if sys.monitoring.get_tool(tool) is None]
    with counting(Derivation(_derive, distinct_arguments)) as counts:
        for scale in (1, 1, 2, -1):
            try:
                _derive(_Document(values=[[1, 2], [3]]), scale)
            except ValueError:
                pass
        _Document(values=[[1]]).model_copy(deep=True)
        _Document(values=[[1]]).model_copy()
    assert [tool for tool in range(6) if sys.monitoring.get_tool(tool) is None] == free
    derived = counts["_derive"]
    assert (derived.calls, len(derived.inputs), derived.inputs["undigested"]) == (4, 3, 0)
    assert (counts.deepcopies, counts.deep_model_copies) == (3, 1)


def test_count_projects_compile_cleanly_with_one_row_per_shared_input_value():
    """Caught: a count test passes because its project no longer compiles the rows it is meant to."""
    shared = compile_project(shared_rows(3), application_registries())
    assert not shared.diagnostics
    assert Counter(row.key.step for row in shared.rows) == dict.fromkeys(
        ("train", "evaluate", "conditions", "velocity", "wide"), 3,
    )
    branched = compile_project(branching(), application_registries())
    assert not branched.diagnostics
    assert {row.key.step for row in branched.rows} == {*CHAIN, "wide", *(step for branch in BRANCHES for step in branch)}


def test_every_work_stamp_is_data(monkeypatch):
    """Caught: a step's stamp holding a function, registry or compiler, which no digest or kept entry can name.

    The registries and compiler code are named once, by `compiler_authority`; a stamp holds only values.
    """
    import io
    import pickle
    from dataclasses import is_dataclass
    from types import MappingProxyType

    from feedbax._frozen_json import FrozenArray, FrozenObject
    from feedbax.contracts.base import SharedModel
    from feedbax.planner import project_plan
    from feedbax.planner.compile_counts import _PLAIN

    held: list[str] = []

    class _Stamp(pickle.Pickler):
        def persistent_id(self, value: object) -> int | None:
            if isinstance(value, type):
                return id(value)
            if isinstance(value, _PLAIN) or is_dataclass(value):
                return None
            held.append(type(value).__qualname__)
            return id(value)

        def reducer_override(self, value: object):
            if isinstance(value, MappingProxyType):
                return dict, (dict(value),)
            # These pickle as a call of the function that finds the one value of their content.
            if isinstance(value, SharedModel):
                return type(value), (value.__dict__, value.model_fields_set)
            if isinstance(value, FrozenObject):
                return dict, (dict(value),)
            if isinstance(value, FrozenArray):
                return list, (list(value),)
            return NotImplemented

    work = project_plan._work
    stamps = 0

    def stamped(previous, current, kind, key, stamp, inputs, reads, using, compute):
        nonlocal stamps
        stamps += 1
        _Stamp(io.BytesIO(), protocol=pickle.HIGHEST_PROTOCOL).dump(stamp)
        return work(previous, current, kind, key, stamp, inputs, reads, using, compute)

    monkeypatch.setattr(project_plan, "_work", stamped)
    for project in (shared_rows(2), branching()):
        incremental = Incremental()
        for _ in range(2):
            incremental(project, application_registries())
    assert stamps and not held
