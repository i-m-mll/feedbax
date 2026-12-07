"""Projects for the compile's count tests: one whose rows share their inputs, and one whose steps branch.

Both compile without saved results and without diagnostics.
"""

from copy import deepcopy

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
    from tests.test_document_train_pair import authored_documents, document_project
    from tests.test_trial_set_fields import _intervention_fixture

    functions, _, _, objective = authored_documents()
    model, task = _intervention_fixture([], [])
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
