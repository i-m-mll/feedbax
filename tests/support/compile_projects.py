"""Projects for the compile's count tests: ones whose rows share their inputs, and one whose steps branch.

Both compile without saved results and without diagnostics.
"""

from copy import deepcopy

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from tests.support.populated_project import evaluate_step, parts


def shared_rows(rows: int) -> Project:
    """A project of `rows` rows in each of its steps, every row of which uses one Model, Task and Objective.

    `train` sweeps its seed over `rows` values; `evaluate` evaluates each of its Models; `velocity` and `wide`, two
    Analyses that share a base, each analyze every Evaluate row. A derivation of the shared documents that runs once per
    row grows with `rows`.
    """
    documents, train, _ = parts()
    trial = train["base"]["inline"]["trial_documents"]
    train = _seeded(train, 0) | {"sweep": {"axes": {"seed": {
        "path": "seed", "values": list(range(rows)),
    }}}}
    return Project.model_validate({"documents": documents, "steps": {
        "train": train,
        "evaluate": evaluate_step("Evaluate", 0, {"step": "train", "checkpoint": "last"}) | {
            "sweep": {"axes": {"model": {"input": "subject"}}},
        },
        "conditions": evaluate_step(
            "Conditions", 0, {"kind": "initial_model", "source": {"document": trial["model"]["document"]}},
            trial["task"]["document"],
        ) | {"sweep": {"axes": {"seed": {"path": "params.seed", "values": list(range(rows))}}}},
        **{name: _analyze(document, "evaluate") | {"sweep": {"axes": {"model": {"input": "states"}}}}
           for name, document in (("velocity", "velocity-analysis"), ("wide", "wide-analysis"))},
    }})


def analyzed_model(rows: int) -> Project:
    """A project whose Analyze step `gain` has `rows` rows, each reading the one Model that `train` makes.

    `gain` sweeps a setting that no Model choice depends on, so every row offers the same choices of the Model's signals
    and wires. Producer-dependent work that runs once per row grows with `rows`.
    """
    documents, train, _ = parts()
    task = train["base"]["inline"]["trial_documents"]["task"]["document"]
    target = {"composites": [], "element": {"kind": "port", "end": {"owner": "inputs", "port": "target_pos"}}}
    position = {"composites": [], "element": {
        "kind": "field", "parent": {"kind": "port", "end": {"owner": "outputs", "port": "effector"}}, "path": ["pos"],
    }}
    documents["gain-analysis"] = {"label": "Gain", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}},
        "operations": {"gain": {
            "label": "Gain", "operation": "feedbax.trial_gain",
            "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
            "params": {"inputs": [target], "outputs": [position]},
        }},
    }}
    return Project.model_validate({"documents": documents, "steps": {
        "train": train,
        "gain": {
            "label": "Gain", "kind": "analyze", "base": {"document": "gain-analysis"},
            "inputs": {
                "model": {"step": "train", "checkpoint": "last"},
                "task": {"kind": "task", "source": {"document": task}},
            },
            "sweep": {"axes": {"iterations": {
                "path": "operations.gain.params.max_iterations", "values": list(range(1, rows + 1)),
            }}},
        },
    }})


CHAIN = ("train", "evaluate", "velocity", "report")
"""The steps of `branching()` that `report` reads, in order: each reads the one before it."""
BRANCHES = (("alone",), ("train-b", "evaluate-b"))
"""The two branches of `branching()` that read no step of `CHAIN` and none of each other's: a Train, and a Train with
the Evaluate that reads it."""


def branching() -> Project:
    """A project whose steps form `CHAIN`, with the Analysis `wide` that also reads `evaluate`, and `BRANCHES`."""
    documents, train, report = parts()
    return Project.model_validate({"documents": documents, "steps": {
        "train": train,
        "evaluate": evaluate_step("Evaluate", 0, {"step": "train", "checkpoint": "last"}),
        "velocity": _analyze("velocity-analysis", "evaluate"),
        "wide": _analyze("wide-analysis", "evaluate"),
        "report": report | {"label": "Report", "inputs": {"velocity_summary": {
            "step": "velocity", "element": "profile", "product": "figure",
        }}},
        "alone": _seeded(train, 2) | {"label": "Alone"},
        "train-b": _seeded(train, 1) | {"label": "Train B"},
        "evaluate-b": evaluate_step("Evaluate B", 1, {"step": "train-b", "checkpoint": "last"}),
    }})


def _analyze(document: str, states: str) -> dict:
    return {"label": document, "kind": "analyze", "base": {"document": document}, "inputs": {"states": {"step": states}}}


def _seeded(train: dict, seed: int) -> dict:
    seeded = deepcopy(train)
    seeded["base"]["inline"]["seed"] = seed
    return seeded


def set_entries(entries: int, rows: int) -> Project:
    """A Train and an Evaluate of its Model with a Set of `entries` entries in its trials, over `rows` seeds.

    Each entry adds a windowed scale of its own factor to the Model's one output wire: the components it adds are its
    own, and the rest of the Model is the base every entry and row shares.
    """
    from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
    from tests.support.document_train_pair import authored_documents, document_project
    from tests.support.trial_set_fields import intervention_fixture

    functions, _, _, objective = authored_documents()
    model, task = intervention_fixture([], [])
    raw = document_project((functions, model, task, objective), evaluation=True)
    window = {"spans": [{
        "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "2 st"},
        "end": {"offset": "2 st"},
    }]}
    raw["documents"]["bank"] = {"label": "Bank", "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {"entries": {
        f"pulse-{index}": {"label": f"Pulse {index}", "differences": {"/interior/wires/out/attachments": {"value": {
            "pulse": {
                "kind": "intervention", "operation": "scale", "window": window,
                "operands": {"factor": {"kind": "value", "value": index + 2}},
            },
        }}}}
        for index in range(entries)
    }}}
    raw["steps"]["train"]["base"]["inline"]["trial_documents"]["input_bindings"] = {"drive": "drive"}
    evaluate = raw["steps"]["baseline"]
    evaluate["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    evaluate["set_fields"] = {"bank": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted", "none": 0}}}
    evaluate["sweep"] = {"axes": {"seed": {"path": "params.seed", "values": list(range(rows))}}}
    return Project.model_validate(raw)


def patched_set_entries(entries: int, rows: int) -> Project:
    """``set_entries``, with the Evaluate's Set used in trials only on the runs of an optional axis value, crossed with
    ``rows`` seeds: half its runs use the Set and half use none."""
    raw = set_entries(entries, rows).model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluate = raw["steps"]["baseline"]
    use = evaluate.pop("set_fields")["bank"]
    evaluate["sweep"]["axes"]["banked"] = {"optional": True, "values": {"on": {"patches": {
        "set_fields.bank": {"value": use},
    }}}}
    return Project.model_validate(raw)


def kept_runs(rows: int, copies: int = 0) -> Project:
    """A Train `train` swept over `rows` seeds, with `copies` copies of its runs on an optional axis, and a Train `kept`
    based on it that keeps its seed-0 run by rule and does not take the copies.

    `kept` has one run at every size; work for it that grows with `rows` or `copies` runs for the base's runs it drops.
    """
    documents, train, _ = parts()
    axes: dict = {"seed": {"path": "seed", "values": list(range(rows))}}
    if copies:
        axes["copy"] = {"optional": True, "values": {
            f"copy-{number}": {"patches": {"training_config.n_batches": {"value": 3}}} for number in range(copies)
        }}
    return Project.model_validate({"documents": documents, "steps": {
        "train": _seeded(train, 0) | {"sweep": {"axes": axes}},
        "kept": {"label": "Kept", "kind": "train", "base": {"step": "train", "where": {"rule": "seed=0"}}, "deltas": [{
            "layer_id": "kept", "patches": [{"path": "training_config.n_batches", "value": 7}],
        }]},
    }})


def repeated_report(rows: int) -> Project:
    """`shared_rows(rows)`'s Train, Evaluate and `velocity`, and a Report that draws `velocity`'s figure once per run.

    The Report's one block repeats over `velocity`'s `model` axis, so its one row binds `rows` members.
    """
    documents, _, report = parts()
    steps = shared_rows(rows).model_dump(mode="json", by_alias=True, exclude_unset=True)["steps"]
    documents["velocity-report"]["payload"]["blocks"][1]["repeat"] = {"axis": "model"}
    return Project.model_validate({"documents": documents, "steps": {
        **{name: steps[name] for name in ("train", "evaluate", "velocity")},
        "report": report | {"inputs": {"velocity_summary": {
            "step": "velocity", "element": "profile", "product": "figure",
        }}},
    }})


def listed_subjects(rows: int) -> Project:
    """An Evaluate `ensemble` of two Model documents, listed with an input axis, crossed with `rows` seeds.

    The second document is based on the first and changes one field; work on a document that runs once per run grows
    with `rows`.
    """
    documents, train, _ = parts()
    trial = train["base"]["inline"]["trial_documents"]
    model = trial["model"]["document"]
    documents["heavy"] = {
        "label": "Heavy", "schema": documents[model]["schema"], "base": {"document": model},
        "differences": {"/interior/components/plant/fields/mass": {"value": 2.0}},
    }
    subjects = [{"kind": "initial_model", "source": {"document": name}} for name in (model, "heavy")]
    return Project.model_validate({"documents": documents, "steps": {
        "ensemble": evaluate_step("Ensemble", 0, subjects, trial["task"]["document"]) | {"sweep": {"axes": {
            "model": {"input": "subject"}, "seed": {"path": "params.seed", "values": list(range(rows))},
        }}},
    }})


def swept_evaluate(entries: int, seeds: int, masses: int) -> Project:
    """A Train, an Evaluate of its Model with its own Task and Objective over every condition, and an Analyze of every
    Evaluate run.

    The Evaluate's runs are a Set of `entries` entries across runs, each adding its own pulse to the Model's drive,
    crossed with `seeds` rollout seeds and `masses` values of the plant's mass. The Task has a validation family of 16
    trials. A seed changes no Model, Task or trial: work on those that grows with `seeds` is repeated.
    """
    from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID

    documents, train, _ = parts()
    trial = train["base"]["inline"]["trial_documents"]
    task, objective = trial["task"]["document"], trial["objective"]["document"]
    documents[task]["payload"]["validation_trials"]["reach"] = {
        "label": "Reach", "over": {"draw": "0..15"},
        "variables": {"start": "polar(0.1 m, draw * 20°)", "target": "polar(0.3 m, draw * 20°)"},
    }
    window = {"spans": [{
        "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "2 st"},
        "end": {"offset": "2 st"},
    }]}
    documents["bank"] = {"label": "Bank", "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {"entries": {
        f"pulse-{index}": {"label": f"Pulse {index}", "differences": {"/interior/wires/drive/attachments": {"value": {
            "pulse": {
                "kind": "intervention", "operation": "scale", "window": window,
                "operands": {"factor": {"kind": "value", "value": index + 2}},
            },
        }}}}
        for index in range(entries)
    }}}
    evaluate = evaluate_step("Evaluate", 0, {"step": "train", "checkpoint": "last"})
    evaluate["base"]["inline"]["trial_documents"] = {"task": {"document": task}}
    evaluate["inputs"]["objective"] = {"kind": "objective", "source": {"document": objective}}
    evaluate["sweep"] = {"axes": {
        "pulse": {"set": "bank"},
        "seed": {"path": "params.seed", "values": list(range(seeds))},
        "mass": {"path": "{component.plant.fields.mass}", "values": [1 + index / 4 for index in range(masses)]},
    }}
    return Project.model_validate({"documents": documents, "steps": {
        "train": train, "evaluate": evaluate, "velocity": _analyze("velocity-analysis", "evaluate"),
    }})
