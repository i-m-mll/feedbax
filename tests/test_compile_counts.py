"""The compile's counting hook and the projects its count tests compile."""

from collections import Counter
import copy
import sys

from pydantic import BaseModel

from feedbax.planner.compile_counts import Derivation, counting, distinct_arguments
from feedbax.planner.project_plan import compile_project
from tests.support.compile_projects import BRANCHES, CHAIN, branching, shared_rows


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
    shared = compile_project(shared_rows(3))
    assert not shared.diagnostics
    assert Counter(row.key.step for row in shared.rows) == dict.fromkeys(
        ("train", "evaluate", "conditions", "velocity", "wide"), 3,
    )
    branched = compile_project(branching())
    assert not branched.diagnostics
    assert {row.key.step for row in branched.rows} == {*CHAIN, "wide", *(step for branch in BRANCHES for step in branch)}
