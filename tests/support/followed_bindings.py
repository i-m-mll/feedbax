"""Builders shared by the tests of followed bindings."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from tests.support.train_dataset_inputs import budget_project

ARMS = {"a-low": "low", "a-high": "high"}


CLIPS = {"a-low": 0.25, "a-high": 0.75}


def _campaign(arms: dict[str, str] = ARMS) -> dict:
    """The budget fixture whose arms also set a training setting each, which a follower may read."""
    raw = budget_project(arms=arms)
    raw["steps"]["campaign"]["sweep"]["axes"]["arm"]["values"] = {
        arm: {"label": arm, "patches": {"settings.grad_clip": {"value": CLIPS.get(arm, 0.5)}}} for arm in arms
    }
    return raw


def _replay(raw: dict, inputs: dict, bindings: dict, sweep: dict | None, scale: object = 1.0) -> dict:
    """An Analyze step that replays a budget, scaled by ``scale``."""
    raw["documents"]["replay-analysis"] = {"label": "Replay", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": inputs | {"budget": {"kind": "dataset", "cardinality": "one"}},
        "operations": {"replay": {
            "label": "Replay", "operation": "budget_input.replay", "params": {"scale": scale},
            "inputs": {"budget": {"input": "budget"}},
        }},
    }}
    raw["steps"]["replay"] = {
        "label": "Replay", "kind": "analyze", "base": {"document": "replay-analysis"}, "inputs": bindings,
        **({"sweep": sweep} if sweep is not None else {}),
    }
    return raw


def following(raw: dict, scale: object = 1.0) -> dict:
    """Replay each campaign network's adversary at the budget and clip its row trained with."""
    return _replay(
        raw, {"model": {"kind": "model"}, "adversary": {"kind": "definition"}},
        {
            "model": {"step": "campaign"}, "adversary": {"of": "model"},
            "budget": {"of": "adversary", "input": "budget"},
        },
        {"axes": {"model": {"input": "model"}}}, scale,
    )


KINDS = {"a-low": "known", "a-high": "hidden", "a-side": "hidden"}


TASKS = {"A": "simple-reaches-task", "B": "other-task"}


def arms_campaign(channels: bool = True) -> dict:
    """A campaign whose arms state a structured setting, and whose side arm also states a channel's weight."""
    raw = _campaign({"a-low": "low", "a-high": "high", "a-side": "side"})
    for arm, value in raw["steps"]["campaign"]["sweep"]["axes"]["arm"]["values"].items():
        value["patches"] = {"settings.arm": {"value": {"kind": KINDS[arm]}}}
        if arm == "a-side" and channels:
            value["patches"]["settings.channels.position"] = {"value": 0.003}
    _replay(raw, {"model": {"kind": "model"}, "adversary": {"kind": "definition"}}, {}, None)
    raw["steps"].pop("replay")
    raw["documents"]["replay-analysis"]["payload"]["operations"]["replay"]["params"]["channels"] = {"velocity": 0.001}
    raw["documents"]["replay-position"] = {
        "label": "Replay with position", "schema": ANALYSIS_SCHEMA, "base": {"document": "replay-analysis"},
        "differences": {"/operations/replay/params/channels/position": {"value": 0.003}},
    }
    return raw


def _member(raw: dict, name: str, model: dict, budget: str, *, task: str = "A", position: bool = False,
            sweep: dict | None = None) -> None:
    """A replay of a producer's runs at a budget, on the plain or the position document, with a Task."""
    raw["steps"][name] = {
        "label": name, "kind": "analyze",
        "base": {"document": "replay-position" if position else "replay-analysis"},
        "inputs": {
            "model": model, "task": {"kind": "task", "source": {"document": TASKS[task]}},
            "budget": {"step": budget, "element": "crossing", "product": "budget"},
        },
    }
    if sweep is not None or "step" in model:
        raw["steps"][name]["sweep"] = sweep or {"axes": {"model": {"input": "model"}}}


def _arm(arm: str) -> dict:
    return {"step": "campaign", "where": {"rule": f"arm={arm}"}}


KNOWN = {"axes": {"model": {"input": "model"}}, "exceptions": {"known": {
    "where": {"rule": "arm=a-low"}, "patches": {"operations.replay.params.arm": {"value": {"kind": "known"}}},
}}}


def read_family(*, exceptions: bool = True, task: bool = True) -> dict:
    raw = arms_campaign()
    _member(raw, "low", _arm("a-low"), "calibration-low", sweep=KNOWN if exceptions else None)
    _member(raw, "high", _arm("a-high"), "calibration-high")
    _member(raw, "side", _arm("a-side"), "calibration-side", position=True, task="B" if task else "A")
    return raw
