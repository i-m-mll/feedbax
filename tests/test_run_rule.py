"""The run rule's written form and the rows it chooses."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from feedbax.contracts.expression_values import (
    CallValue, Level, LiteralValue, NameValue, Problem, Site, ValueBase, ValueType,
)
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import compile_project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import BestRank, ConditionalProduct
from feedbax.contracts.project_sweep import Sweep, expand_sweep
from feedbax.contracts.run_rule import choose, metric_condition_holds, value_text
from feedbax.contracts.expression_text import (
    RuleBest, RuleChoice, RuleCondition, RuleInterval, RuleWithout, parse, parse_rule,
)
from tests.support.saved_update_series import definition
from tests.support.application_registry import application_registries


def test_rule_forms_parse_into_separate_terms() -> None:
    """A rule's terms stay separate (catches the grammar joining ``1 lr`` or reading ``0..9`` as numbers)."""
    terms = parse_rule("seed % 2 == 1 lr>=0.01 seed=0,2,4 seed=0..9 and noise=low lowest 3 loss per lr, seed")
    assert not isinstance(terms, Problem)
    parity, rate, listed, ranged, noise, best = terms
    assert isinstance(parity, RuleCondition) and isinstance(rate, RuleCondition)
    assert parity.expression == CallValue(function="eq", args=(
        CallValue(function="mod", args=(NameValue(reference="seed"), LiteralValue(value=2))), LiteralValue(value=1),
    ))
    assert rate.expression == CallValue(function="ge", args=(NameValue(reference="lr"), LiteralValue(value=0.01)))
    assert listed == RuleChoice("seed", tuple(LiteralValue(value=v) for v in (0, 2, 4)), listed.span)
    assert ranged == RuleInterval("seed", LiteralValue(value=0), LiteralValue(value=9), ranged.span)
    assert noise == RuleChoice("noise", (NameValue(reference="low"),), noise.span)
    assert best == RuleBest("min", 3, "loss", ("lr", "seed"), best.span)
    assert parse_rule("") == ()


def test_units_still_read_in_fields() -> None:
    """Rules take no units, but a field's ``3 ms`` keeps its unit (catches the two grammars sharing one lexer)."""
    site = Site(expected=ValueType(base=ValueBase.REAL), finest=Level.RUN)
    parsed = parse("3 ms", site)
    assert not isinstance(parsed, tuple)
    assert parsed.value == LiteralValue(value=3, unit="ms")


@dataclass(frozen=True)
class _Coordinate:
    value_id: str
    value: object


_RATES = (0.001, 0.003, 0.01, 0.03)


def _grid(seeds: int = 4) -> list[dict[str, _Coordinate]]:
    return [
        {"seed": _Coordinate(f"value-{seed}", seed), "lr": _Coordinate(f"rate-{index}", rate)}
        for seed in range(seeds) for index, rate in enumerate(_RATES)
    ]


def test_axis_terms_intersect_by_value_not_by_value_id() -> None:
    """``seed=0..2 lr>=0.01`` over a 4 x 4 sweep chooses 3 x 2 runs (catches terms joined by or, or matched by ID)."""
    chosen = choose("seed=0..2 lr>=0.01", _grid(), coordinates=lambda row: row, producer="train")
    assert sorted((row["seed"].value, row["lr"].value) for row in chosen.rows) == [
        (seed, rate) for seed in range(3) for rate in (0.01, 0.03)
    ]
    assert len(choose("seed % 2 == 1 lr>=0.01", _grid(), coordinates=lambda row: row, producer="train").rows) == 4


def _swept(seeds: range, rule: str) -> dict:
    raw = definition("last")
    train = raw["steps"]["train"]
    train["base"]["inline"]["seed"] = 0
    rate = "settings.optimizer.learning_rate.value"
    train["sweep"] = {"axes": {
        "seed": {"values": {f"s{seed}": {"value": seed, "patches": {"seed": {"value": seed}}} for seed in seeds}},
        "lr": {"values": {f"r{i}": {"value": v, "patches": {rate: {"value": v}}} for i, v in enumerate(_RATES)}},
    }}
    raw["steps"]["baseline"]["inputs"]["subject"]["where"] = {"rule": rule}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    return raw


def _evaluations(raw: dict) -> list:
    plan = compile_project(Project.model_validate(raw), application_registries())
    assert not plan.diagnostics, plan.diagnostics
    return [run for run in plan.runs if run.kind == "evaluate"]


def test_a_stored_rule_is_resolved_when_the_plan_is_made() -> None:
    """Adding a seed to the producer adds the runs ``seed>=2`` chooses (catches a rule resolved when written)."""
    assert len(_evaluations(_swept(range(4), "seed>=2 lr=0.01"))) == 2
    assert len(_evaluations(_swept(range(5), "seed>=2 lr=0.01"))) == 3


def test_best_per_axis_plans_one_ranked_row_per_group() -> None:
    """``lowest 1 train_loss per lr`` plans one row per learning rate, ranked once the Train runs finish."""
    runs = _evaluations(_swept(range(3), "lowest 1 train_loss per lr"))
    ranks = [run.inputs["subject"].member.reference for run in runs]
    assert all(isinstance(rank, BestRank) and rank.metric == "train_loss" and rank.order == "min" for rank in ranks)
    assert sorted(run.inputs["subject"].member.key for run in runs) == sorted(f"lr=r{i}/rank-1" for i in range(4))
    assert all(len(rank.candidates) == 3 for rank in ranks)


@pytest.mark.parametrize("rule", ["sed=0", "lost<0.1", "seed=9", "seed>9"])
def test_a_rule_is_refused_on_its_field(rule: str) -> None:
    """A mistyped axis, an unknown final metric, an absent axis value and an empty choice are refused at ``where.rule``."""
    plan = compile_project(Project.model_validate(_swept(range(2), rule)), application_registries())
    [problem] = [problem for problem in plan.diagnostics if problem.step == "baseline"]
    assert problem.path == "inputs.subject.where.rule"



def test_metric_conditions_plan_one_fixed_row_per_candidate():
    raw = _swept(range(3), "lr=0.01 train_loss < seed")
    # The reader need not author a sweep to get one row per candidate.
    del raw["steps"]["baseline"]["sweep"]
    raw["steps"]["train"]["base"]["inline"]["training_config"]["replicates"] = 2
    plan = compile_project(Project.model_validate(raw), application_registries())
    assert not plan.diagnostics, plan.diagnostics
    assert all("train_loss" in run.metric_names for run in plan.runs if run.kind == "train")
    candidates = [run for run in plan.runs if run.kind == "evaluate"]
    assert len(candidates) == 3
    for candidate in candidates:
        decoded = decode_request(plan.requests[candidate.request_id], plan.documents.__getitem__)
        (member,) = decoded.inputs["subject"]
        assert isinstance(member.reference, ConditionalProduct)
        assert candidate.inputs["subject"].member.reference == member.reference
        assert member.reference.request_id.startswith("train:")
        assert metric_condition_holds(member.reference.conditions, lambda _: 0.25) is (
            candidate.coordinates["seed"].value >= 1
        )


def test_without_is_a_term_and_a_value_named_without_is_written_quoted() -> None:
    """``without`` reads as a term, and an axis value so named survives value_text (catches it read as the keyword)."""
    terms = parse_rule("without dose, cell lowest 1 loss")
    assert not isinstance(terms, Problem)
    assert terms[0] == RuleWithout(("dose", "cell"), terms[0].span)
    written = value_text(_Coordinate("without", "without"))
    assert parse_rule(f"arm={written}") == (RuleChoice("arm", (NameValue(reference="without"),), parse_rule(f"arm={written}")[0].span),)


def _dosed(rule: str) -> dict:
    raw = _swept(range(2), rule)
    raw["steps"]["train"]["sweep"]["axes"]["dose"] = {
        "optional": True, "values": {"double": {"patches": {"training_config.n_batches": {"value": 8}}}},
    }
    return raw


def _subject_rows(runs: list) -> list[str]:
    return sorted(run.inputs["subject"].producer.row for run in runs)


def test_without_chooses_the_runs_an_optional_axis_keeps_and_none_it_adds() -> None:
    """``without dose`` chooses the producer's own runs (catches dose runs chosen, or own runs read as having a value)."""
    own = _subject_rows(_evaluations(_swept(range(2), "")))
    assert len(own) == 8
    assert _subject_rows(_evaluations(_dosed("without dose"))) == own


def test_without_an_axis_the_producer_does_not_sweep_is_refused_naming_it() -> None:
    """A renamed or removed axis is refused at the rule, not read as choosing every run."""
    plan = compile_project(Project.model_validate(_swept(range(2), "without dose")), application_registries())
    [problem] = [problem for problem in plan.diagnostics if problem.step == "baseline"]
    assert problem.path == "inputs.subject.where.rule" and "dose is not swept" in problem.detail


def test_without_ranks_among_the_runs_it_keeps() -> None:
    """``without dose lowest 1 …`` ranks only the producer's own runs (catches the dose runs among the candidates)."""
    runs = _evaluations(_dosed("without dose lowest 1 train_loss per lr"))
    subjects = [run.inputs["subject"] for run in runs]
    assert len(subjects) == 4
    assert all(
        len(subject.member.reference.candidates) == 2 and not any("dose=" in c.row for c in subject.candidates)
        for subject in subjects
    )


def test_without_chooses_the_runs_a_conditioned_axis_left_in_an_exception() -> None:
    """An exception ``without gain`` patches the runs the conditioned ``gain`` axis did not choose."""
    sweep = Sweep.model_validate({
        "axes": {
            "mode": {"values": {"a": {"patches": {"x.mode": {"value": 1}}}, "b": {"patches": {"x.mode": {"value": 2}}}}},
            "gain": {"values": {"low": {"patches": {"x.gain": {"value": 5}}}}, "where": {"rule": "mode=a"}},
        },
        "exceptions": {"fix": {"where": {"rule": "without gain"}, "patches": {"x.other": {"value": 9}}}},
    })
    patched = sorted(row.id for row in expand_sweep(sweep) if "x.other" in row.patches)
    assert patched == ["mode=b"]


@pytest.mark.parametrize("binding", [{"query": {"run_ids": ["a"]}}, {"subset": "chosen"}])
def test_a_store_query_or_a_named_subset_alone_is_refused_on_the_input_when_read(binding: dict) -> None:
    """A form no role binds is refused on the input when the project is read, not later at plan."""
    raw = _swept(range(2), "")
    raw["steps"]["baseline"]["inputs"]["subject"] = binding
    with pytest.raises(ValidationError) as refused:
        Project.model_validate(raw)
    assert all(error["loc"][:4] == ("steps", "baseline", "inputs", "subject") for error in refused.value.errors())
