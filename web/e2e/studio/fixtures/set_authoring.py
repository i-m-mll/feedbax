"""Seed projects whose steps read Sets."""

from tests.support.browser_seed_actions import HomeSeed, print_action
from copy import deepcopy

from web.e2e.studio.fixtures.canonical_evaluate import _seed


def seed(home: str, project_id: str):
    """An Evaluate step over two Train steps' models, and a third Train step that reads the same Model."""
    from tests.support.saved_light_run import saved_light_definition

    raw = saved_light_definition(paired=True)
    steps = raw["steps"]
    for name in ("baseline", "report", "analyze"):
        steps.pop(name, None)
    steps["train_b"] = deepcopy(steps["train"]) | {"label": "Train b"}
    steps["train_b"]["base"]["inline"]["settings"]["optimizer"]["learning_rate"]["value"] = 0.003
    steps["other"] = deepcopy(steps["train"]) | {"label": "Other"}
    evaluate = steps.pop("conditions")
    evaluate["label"] = "Pair"
    evaluate["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    evaluate["inputs"]["subject"] = [{"step": "train", "checkpoint": "last"}, {"step": "train_b", "checkpoint": "last"}]
    steps["pair"] = evaluate
    for name in ("velocity-analysis", "velocity-figure", "velocity-report"):
        raw["documents"].pop(name, None)
    return _seed(home, project_id, raw)


def seed_entries(home: str, project_id: str):
    """A Train step whose required sweep reads a Set of two entries with no differences."""
    from tests.support.saved_light_run import saved_light_definition

    raw = saved_light_definition(paired=True)
    raw["steps"] = {"train": raw["steps"]["train"]}
    for name in ("velocity-analysis", "velocity-figure", "velocity-report"):
        raw["documents"].pop(name, None)
    raw["documents"]["set"] = {
        "schema": "feedbax.set_document.v2", "label": "Set",
        "payload": {"entries": {"light": {"label": "Light"}, "heavy": {"label": "Heavy"}}},
    }
    raw["steps"]["train"]["sweep"] = {"axes": {"set": {"set": "set"}}}
    return _seed(home, project_id, raw)


def seed_window(home: str, project_id: str, *, weighted: bool = False):
    """A Model force pulse whose onset is declared by one Set entry."""
    from tests.support.managed_train_fixture import managed_train_project

    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["pulses"] = {
        "schema": "feedbax.set_document.v2",
        "label": "Pulses",
        "payload": {"entries": {
            "nominal": {"label": "Nominal"},
            "force": {
                "label": "Force",
                "task_variables": {"onset": {
                    "label": "Onset",
                    "type": {"base": "real", "dimensions": {"time": 1}},
                    "value": "0.1 s",
                }},
                "differences": {"/interior/wires/drive/attachments": {"value": {"pulse": {
                    "kind": "intervention", "operation": "add",
                    "operands": {"value": {"kind": "value", "value": "[0.5, 0]"}},
                    "window": {"spans": [{
                        "kind": "interval",
                        "start": {"anchor": {"kind": "trial", "edge": "start"},
                                  "offset": "onset"},
                        "end": {"offset": "5 st"},
                    }]},
                }}}},
            },
        }},
    }
    train = raw["steps"]["train"]
    if weighted:
        train["set_fields"] = {"pulse": {
            "axis": {"set": "pulses"},
            "sampling": {"kind": "weighted", "none": 0, "weights": {"nominal": 0, "force": 1}},
        }}
    else:
        train["sweep"] = {"axes": {"pulse": {"set": "pulses"}}}
    return _seed(home, project_id, raw)


ACTIONS = {
    "seed": HomeSeed(seed),
    "seed_entries": HomeSeed(seed_entries),
    "seed_window": HomeSeed(seed_window),
}


if __name__ == "__main__":
    print_action(ACTIONS)
