"""The document harness's fixtures: a stored payload of each document kind and an inline payload of each step kind."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.rollout import ROLLOUT_TYPE
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from tests.support.python_task import REACHING_TASK

SHA = "d" * 64
OBJECT = {"sha256": SHA, "size_bytes": 42}
TASK = {
    "id": "task", "variables": {}, "signals": {}, "fixed_steps": None,
    "epochs": {"trial": {"label": "Trial", "end": {"kind": "length", "length": "1 st"}}},
}
FIGURE = {
    "data": ["summary"], "theme": "plotly_white",
    "layout": {"velocity": {"row": 1, "col": 1}, "markers": {"row": 1, "col": 2}},
    "layers": {
        "mean": {"mark": "line", "role": "summary", "panel": "velocity", "encode": {"x": "time", "y": "mean"}},
        "bounds": {
            "mark": "band", "role": "summary", "panel": "velocity", "style": {"band_alpha": 0.2},
            "encode": {"x": "time", "y": "mean", "lower": "lower", "upper": "upper"},
        },
        "zero": {"mark": "rule", "role": "summary", "panel": "markers", "encode": {"axis": "x", "at": 0.0}},
    },
}
TIME = "200 ms"
MODEL = {
    "step_seconds": "0.01 s", "ports": {}, "interior": {"components": {
        "cell": {"kind": "leaf", "label": "Cell", "type": "feedbax.VanillaRNN", "fields": {"hidden_size": 4, "tau": TIME}},
    }},
}
METHOD = "feedbax.supervised_gradient"
TRAIN_SETTINGS = {
    "grad_clip": 1.0,
    "optimizer": {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.01}, "b1": 0.9},
}
ANALYSIS = {
    "inputs": {"states": {"kind": "dataset", "cardinality": "many"}, "adversary": {"kind": "definition"}},
    "operations": {"summary": {
        "label": "Velocity", "operation": "feedbax.summarize",
        "params": {
            "ddof": 0, "bounds_scale": {"of": "adversary", "value": "settings.grad_clip"},
            "variable": "parallel_velocity", "over": ["trial"],
        },
        "inputs": {"dataset": {"input": "states"}}, "keep": False,
    }},
    "views": {
        "profile": {"label": "Profile", "figure": FIGURE, "inputs": {"summary": {"input": "states"}}},
        "table": {"label": "Velocity by condition", "table": {
            "rows": ["condition"],
            "columns": [
                {"value": "condition", "header": None, "format": None},
                {"value": "mean", "header": "Velocity", "format": ".2f"},
            ],
            "select": {},
        }, "inputs": {"summary": {"element": "summary", "product": "summary"}}},
    },
}
COMPOSITE = {
    "inputs": {"states": {"kind": "dataset"}},
    "operations": {"align": {
        "label": "Align", "operation": "feedbax.summarize", "params": {"variable": "velocity", "over": ["trial"], "ddof": 0},
        "inputs": {"dataset": {"input": "states"}}, "keep": True,
    }},
    "outputs": {"aligned": {"element": "align", "product": "summary"}},
}
COMPOSED_ANALYSIS = ANALYSIS | {"operations": ANALYSIS["operations"] | {
    "inline": {
        "base": {"inline": COMPOSITE}, "inputs": {"states": {"input": "states"}}, "label": "Reach frame", "keep": False,
    },
    "named": {
        "base": {"document": "fixture"}, "inputs": {"states": {"element": "inline", "product": "aligned"}},
        "differences": {"/operations/align/params/over": {"value": ["condition"]}},
    },
    "packaged": {
        "base": {"document": "feedbax.change-against-the-undisturbed-trial"},
        "inputs": {"dataset": {"element": "inline", "product": "aligned"}},
        "differences": {"/operations/change/params/pair_by": {"value": ["level"]}},
    },
}}
"""An Analysis that places one composite inline, names another by document, and names one a package ships, each with
its differences."""
REPORT = {
    "title": "Report", "blocks": [
        {"markdown": "## Summary"}, {"figure": "velocity", "caption": None}, {"table": "values", "caption": None},
        {"figure": "gains", "caption": None, "repeat": {"axis": "ensemble", "layout": "stacked"}},
    ],
    "completeness": "complete",
}
DOCUMENT_FIXTURES = {
    STORED_MODEL_DOCUMENT_SCHEMA_ID: MODEL,
    STORED_TASK_DOCUMENT_SCHEMA_ID: TASK,
    "feedbax.spec.python_task": {"type": REACHING_TASK, "params": {"n_steps": 50, "x": 0.15, "y": 0.0}},
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID: {"id": "score", "terms": {
        "effort": {"enabled": True, "weight": 1, "measure": 2, "reduction": "mean"},
    }},
    "feedbax.spec.training_document": {
        "method": METHOD, "settings": TRAIN_SETTINGS,
        "training_config": {"batch_size": 128, "checkpoints": [{"at": 10}, {"every": 50, "from": 100}], "replicates": 1},
    },
    LOADED_MODEL_SCHEMA_ID: {
        "model": {"document": "model"}, "model_revision": OBJECT, "archive": None,
        "weights": {"sha256": "e" * 64, "size_bytes": 54}, "encoding_sha256": "f" * 64,
    },
    "feedbax.set_document.v2": {"entries": {"nominal": {
        "label": "Nominal",
        "differences": {
            "/interior/components/cell/fields/tau": {"value": TIME},
            "/interior/components/cell/fields/hidden_size": {"value": 4},
        },
        "training": {"/settings/grad_clip": {"value": 0.5}},
    }}},
    ANALYSIS_SCHEMA: COMPOSED_ANALYSIS,
    STORED_FIGURE_DOCUMENT_SCHEMA_ID: FIGURE,
    "feedbax.report_document.v1": REPORT,
    "subset": {"rule": "", "clauses": [{"noise": [{"id": "nominal", "label": "Nominal"}]}]},
}

TRIALS = {"model": MODEL, "task": TASK, "objective": DOCUMENT_FIXTURES[STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID]}
STEP_FIXTURES = {
    "train": {"method": METHOD, "training_config": {"n_batches": 3, "replicates": 1, "checkpoints": [{"at": 2}]},
              "settings": TRAIN_SETTINGS,
              "trial_documents": TRIALS | {"input_bindings": {}}},
    "synthesize": TRIALS | {"method": "feedbax.constant_parameters", "settings": {"value": 0.0}},
    "evaluate": {"evaluation_type": ROLLOUT_TYPE, "params": {
        "seed": 7, "trial_policy": "paired", "variation": [],
        "trial_set": {"kind": "every_condition"},
    }},
    "analyze": ANALYSIS,
    "report": REPORT,
}
