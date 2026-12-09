from feedbax.bin.label_advice import redundant_label_advice
from feedbax.contracts.project import Project


PILOT = ("Hold pilot",)
BANK = (*PILOT, "Test bank")
RESPONSES = (*BANK, "Responses")


def _step(label: str, group: tuple[str, ...], **extra) -> dict:
    inline = {"evaluation_type": "feedbax.rollout", "params": extra.pop("params", {"seed": 1})}
    return {"kind": "evaluate", "label": label, "base": {"inline": inline}, "group": list(group)} | extra


def _named(label: str | None, values: dict) -> dict:
    return {"axes": {"axis": ({"label": label} if label else {}) | {"values": values}}}


def _project() -> Project:
    return Project.model_validate({"steps": {
        "nominal": _step("Nominal", ()),
        "hold-nominal": _step("Hold Nominal", PILOT),
        "reader": _step("Nominal", PILOT, inputs={"model": {"step": "nominal"}}, sweep={"axes": {"model": {"input": "model"}}}),
        "peak-speed": _step("Peak speed analysis", BANK),
        "reach-analysis": _step("Reach analysis", BANK),
        "hold-analysis": _step("Hold analysis", BANK),
        "spread": _step("Spread", BANK, sweep=_named("Noise", {"low": {"value": 1}, "high": {"value": 2}})),
        "units": _step("Units", (*BANK, "Test bank hidden state")),
        "peak": _step("Responses at peak", RESPONSES),
        "late-reach": _step("Late reach", RESPONSES),
        "late-hold": _step("Late hold", RESPONSES),
        "late-return": _step("Late return", RESPONSES),
        "early-reach": _step("Early reach, random window", RESPONSES),
        "early-hold": _step("Early hold, random window", RESPONSES),
        "mid": _step("Mid, random window", RESPONSES),
        "continuous": _step("Continuous", RESPONSES),
        "continuous-again": _step("continuous", RESPONSES),
        "adversary": _step("Adversary, 400 updates", RESPONSES, params={"seed": 400.0}),
        "reach-12": _step("Reach 12", RESPONSES),
        "load": _step("Load, strong", RESPONSES, sweep=_named(None, {"strong": {"label": "Strong"}, "weak": {"label": "Weak"}})),
        "timing": _step("Timing", RESPONSES, sweep=_named("Probes", {
            "random": {"label": "Random-window probes"}, "full": {"label": "Full-window probes"},
        })),
    }})


def _found(rule: str) -> set[tuple[tuple[str, ...], frozenset[str]]]:
    return {(item.group, frozenset(item.members)) for item in redundant_label_advice(_project()) if item.rule == rule}


def test_a_label_containing_a_whole_group_name_on_its_path_is_reported_on_that_group():
    """Caught: a step label or a child group's name that repeats a name on its path is missed at depth, or a label
    sharing only part of a group's name ("Hold Nominal" in "Hold pilot") is reported."""
    assert _found("group_name") == {(RESPONSES, frozenset({"peak"})), (BANK, frozenset({"units"}))}


def test_three_labels_sharing_a_leading_phrase_or_qualifier_are_reported():
    """Caught: a leading or qualifier cluster of three is missed, or two sharers or a shared head noun
    ("... analysis") is reported."""
    assert _found("shared_phrase") == {
        (RESPONSES, frozenset({"late-reach", "late-hold", "late-return"})),
        (RESPONSES, frozenset({"early-reach", "early-hold", "mid"})),
    }


def test_a_label_stating_its_own_steps_value_is_reported():
    """Caught: a qualifier equal to a value label, or a number the step writes, is missed; or a label equal to the
    label of the step an input axis reads, or a number the step does not write, is reported."""
    assert _found("own_value") == {(RESPONSES, frozenset({"adversary"})), (RESPONSES, frozenset({"load"}))}


def test_two_steps_in_one_group_with_one_label_are_reported():
    """Caught: labels equal up to case are missed, or steps of one label in different groups are reported."""
    assert _found("duplicate") == {(RESPONSES, frozenset({"continuous", "continuous-again"}))}


def test_a_value_label_repeating_its_axis_label_is_reported():
    """Caught: value labels that repeat their axis's label are missed, or values with no label are reported."""
    assert _found("value_label") == {(RESPONSES, frozenset({"timing"}))}
