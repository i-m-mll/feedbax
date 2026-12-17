"""A stored key must affect what the project reads, and each write must be stable."""

from copy import deepcopy
from functools import partial, reduce
import json
from operator import getitem
from pathlib import Path
from typing import Annotated, get_args

import jax.numpy as jnp
import numpy as np
from fastapi.testclient import TestClient
from pydantic import Field
import pytest

from feedbax.application.project_parsimony import authored_key_paths, without_authored_key
from feedbax.application.bundle import BootstrapState
from feedbax.application.stored_regions import StoredRegionRegistries, stored_defaults_manifest
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import CanonicalJsonError, canonical_json_v2_bytes
from feedbax.contracts.document_kinds import document_kinds
from feedbax.contracts.jobs import GPU_COMPUTE_SLOTS
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID, StoredFigureDocument
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project import (
    BasedDocument, Project, RootDocument, Step, StepKind, apply_differences, diff, json_pointer_parts, step_keep, step_kept_outputs,
    step_set_fields,
)
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project, parse_text_project_files, TextProjectManifest
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode, compose_document
from feedbax.contracts.project_storage import stored_keyed_collection, stored_project_value, write_project_file
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import ROLLOUT_TYPE
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.store_collection import COLLECTION_LIST_SCHEMA, CollectionList
from feedbax.contracts.side_run import SIDE_RUN_SCHEMA, SideRunRecord
from feedbax.contracts.studio_authoring import StudioAuthoringChange, StudioAuthoringSequence
from feedbax.contracts.studio_project import PresentationDocument
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from feedbax.contracts.train_settings import normalize_train_method
from feedbax.desktop.machines import MACHINES_SCHEMA, Machines
from feedbax.desktop.venue_release import RUNPOD_PLATFORM
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import compile_project, project_variants
from feedbax.persistence.liveness import document_roots
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.runtime.graph import Graph
from feedbax.studio.authoring import project_train_fields
from feedbax.studio.selection import StoredEdit, TrainSelection
from feedbax.training.method_runtime import initialize_method
from feedbax.training.methods import TrainingMethodRegistry, TrainingState, register_training_method, training_method
from feedbax.web import app as studio_app
from tests.support.application_registry import application_regions, application_registries
from tests.support.checked_runs import whole_train_runs
from tests.support.python_task import REACHING_TASK, reaching_python_task  # noqa: F401
from tests.support.project_files import changing
from tests.support import project_parsimony as parsimony
from tests.support.project_parsimony import _meaning, read, verify_essential_keys, verify_parsimony
from tests.support.saved_project import save_project
from tests.support.refusals import placed

_SHA = "d" * 64
_OBJECT = {"sha256": _SHA, "size_bytes": 42}
_TASK = {
    "id": "task", "variables": {}, "signals": {}, "fixed_steps": None,
    "epochs": {"trial": {"label": "Trial", "end": {"kind": "length", "length": "1 st"}}},
}
_FIGURE = {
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
_TIME = "200 ms"
_MODEL = {
    "step_seconds": "0.01 s", "ports": {}, "interior": {"components": {
        "cell": {"kind": "leaf", "label": "Cell", "type": "feedbax.VanillaRNN", "fields": {"hidden_size": 4, "tau": _TIME}},
    }},
}
_METHOD = "feedbax.supervised_gradient"
_TRAIN_SETTINGS = {
    "grad_clip": 1.0,
    "optimizer": {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.01}, "b1": 0.9},
}
_ANALYSIS = {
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
        "profile": {"label": "Profile", "figure": _FIGURE, "inputs": {"summary": {"input": "states"}}},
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
_COMPOSITE = {
    "inputs": {"states": {"kind": "dataset"}},
    "operations": {"align": {
        "label": "Align", "operation": "feedbax.summarize", "params": {"variable": "velocity", "over": ["trial"], "ddof": 0},
        "inputs": {"dataset": {"input": "states"}}, "keep": True,
    }},
    "outputs": {"aligned": {"element": "align", "product": "summary"}},
}
_COMPOSED_ANALYSIS = _ANALYSIS | {"operations": _ANALYSIS["operations"] | {
    "inline": {
        "base": {"inline": _COMPOSITE}, "inputs": {"states": {"input": "states"}}, "label": "Reach frame", "keep": False,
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
_REPORT = {
    "title": "Report", "blocks": [
        {"markdown": "## Summary"}, {"figure": "velocity", "caption": None}, {"table": "values", "caption": None},
        {"figure": "gains", "caption": None, "repeat": {"axis": "ensemble", "layout": "stacked"}},
    ],
    "completeness": "complete",
}
_DOCUMENT_FIXTURES = {
    STORED_MODEL_DOCUMENT_SCHEMA_ID: _MODEL,
    STORED_TASK_DOCUMENT_SCHEMA_ID: _TASK,
    "feedbax.spec.python_task": {"type": REACHING_TASK, "params": {"n_steps": 50, "x": 0.15, "y": 0.0}},
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID: {"id": "score", "terms": {
        "effort": {"enabled": True, "weight": 1, "measure": 2, "reduction": "mean"},
    }},
    "feedbax.spec.training_document": {
        "method": _METHOD, "settings": _TRAIN_SETTINGS,
        "training_config": {"batch_size": 128, "checkpoints": [{"at": 10}, {"every": 50, "from": 100}], "replicates": 1},
    },
    LOADED_MODEL_SCHEMA_ID: {
        "model": {"document": "model"}, "model_revision": _OBJECT, "archive": None,
        "weights": {"sha256": "e" * 64, "size_bytes": 54}, "encoding_sha256": "f" * 64,
    },
    "feedbax.set_document.v2": {"entries": {"nominal": {
        "label": "Nominal",
        "differences": {
            "/interior/components/cell/fields/tau": {"value": _TIME},
            "/interior/components/cell/fields/hidden_size": {"value": 4},
        },
        "training": {"/settings/grad_clip": {"value": 0.5}},
    }}},
    ANALYSIS_SCHEMA: _COMPOSED_ANALYSIS,
    STORED_FIGURE_DOCUMENT_SCHEMA_ID: _FIGURE,
    "feedbax.report_document.v1": _REPORT,
    "subset": {"rule": "", "clauses": [{"noise": [{"id": "nominal", "label": "Nominal"}]}]},
}

_TRIALS = {"model": _MODEL, "task": _TASK, "objective": _DOCUMENT_FIXTURES[STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID]}
_STEP_FIXTURES = {
    "train": {"method": _METHOD, "training_config": {"n_batches": 3, "replicates": 1, "checkpoints": [{"at": 2}]},
              "settings": _TRAIN_SETTINGS,
              "trial_documents": _TRIALS | {"input_bindings": {}}},
    "synthesize": _TRIALS | {"method": "feedbax.constant_parameters", "settings": {"value": 0.0}},
    "evaluate": {"evaluation_type": ROLLOUT_TYPE, "params": {
        "seed": 7, "trial_policy": "paired", "variation": [],
        "trial_set": {"kind": "every_condition"},
    }},
    "analyze": _ANALYSIS,
    "report": _REPORT,
}


def _variants(project: Project) -> dict[str, Project]:
    return project_variants(project, application_registries())


@pytest.fixture(autouse=True)
def _installed_regions(request, monkeypatch):
    """Read each test with the application it installs: some install the reaching task or a training method."""
    if "reaching_python_task" in request.fixturenames:
        request.getfixturevalue("reaching_python_task")
    monkeypatch.setattr(parsimony, "regions", application_regions())


class _PriceSettings(StrictModel):
    knots: list[Annotated[float, Field(gt=0.0)]] = Field(min_length=2)
    ratio: float = Field(default=0.5, gt=0.0, title="Target ratio")


class _SequenceSettings(StrictModel):
    prices: _PriceSettings


def _sequence_start(settings: _SequenceSettings, graph, _key):
    return TrainingState(graph, jnp.dot(jnp.asarray(settings.prices.knots), jnp.array([1, 4, 2])))


@training_method(settings=_SequenceSettings, init=_sequence_start, label="Sequence witness")
def _sequence_update(state, _context):
    return state, {}


@pytest.fixture
def sequence_method(monkeypatch):
    registry = TrainingMethodRegistry("training method")
    key = "sequence_fixture.update"
    register_training_method(
        registry, _sequence_update, callable_declaration(_sequence_update),
        key=key, source=DistributionSource("sequence_fixture", "sequence-fixture", "0.0.1"),
    )
    registered = application_registries(training_methods=registry)

    async def supply_application():
        return BootstrapState(registered)

    monkeypatch.setattr(parsimony, "regions", StoredRegionRegistries(registered))
    monkeypatch.setattr(studio_app, "compose_application", supply_application)
    return key, registered


@pytest.mark.parametrize("placement", ["step", "document"])
def test_train_settings_rule_stays_compact_and_round_trips(tmp_path, sequence_method, placement):
    key, _ = sequence_method

    def saved(count):
        text = f"geomspace(0.02, 1, {count})"
        payload = {"method": key, "settings": {"prices": {"knots": text, "ratio": 0.5}}}
        if placement == "document":
            document = RootDocument(schema="feedbax.spec.training_document", label="Sequence settings",
                                    payload=payload | {"training_config": {"batch_size": 1}})
            project = Project(documents={"training": document})
            path, fields = "documents/training.json", ("payload", "settings", "prices")
        else:
            step = Step.model_validate({"label": "Train", "kind": "train", "base": {"inline": (
                _STEP_FIXTURES["train"] | payload
            )}})
            project = Project(steps={"train": step})
            path, fields = "steps/train.json", ("base", "inline", "settings", "prices")
        files = verify_parsimony(tmp_path, project)
        assert reduce(getitem, fields, json.loads(files[path])) == {"knots": text}
        return len(files[path])

    assert saved(1000) - saved(10) == 2


def _sequence_project(key, knots):
    project = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = project["steps"]["simple-reaches"]
    project["steps"] = {"train": train}
    train["base"]["inline"].update(method=key, settings={"prices": {"knots": knots}})
    return Project.model_validate(project)


def test_train_sequence_rule_runs_as_the_same_typed_values_as_a_list(sequence_method):
    key, registries = sequence_method
    spelling = "geomspace(0.25, 1, 3)"
    with_rule = _sequence_project(key, spelling)
    writes = []

    def store(patches):
        writes.extend(patches)
        return StoredEdit([])

    projection = project_train_fields(
        with_rule, "train", registries, StudioAuthoringChange(field="/settings/prices/knots", value="1..3"),
        TrainSelection((), None, None, False, store),
    )
    field = next(field for field in projection.fields if field.id == "/settings/prices/knots")
    assert isinstance(field.control, StudioAuthoringSequence)
    assert field.value == spelling
    edit, = writes
    assert (edit.path, edit.value) == ("settings.prices.knots", "1..3")

    ruled = compile_project(with_rule, registries)
    listed = compile_project(_sequence_project(key, [0.25, 0.5, 1.0]), registries)
    assert not ruled.diagnostics and not listed.diagnostics
    run, = ruled.runs
    assert run.request_id == listed.runs[0].request_id
    spec = decode_request(ruled.requests[run.request_id], ruled.documents.__getitem__).spec
    _, method, settings = normalize_train_method(spec, registries.training_methods)
    initialized = initialize_method(method, settings, models=(Graph(nodes={}),), seed=0, replica_ids=("0",))
    np.testing.assert_array_equal(initialized.extra, [4.25])


def test_train_refuses_invalid_rule_and_scalar_edits_and_locates_seeded_values(tmp_path, monkeypatch, sequence_method):
    key, _ = sequence_method
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    root = tmp_path / "sequence-fixture"
    project = _sequence_project(key, "geomspace(0.25, 1, 3)")
    save_project(root, project)
    step = root / "steps/train.json"
    original = step.read_bytes()
    route = "/api/projects/sequence-fixture"
    with TestClient(studio_app.create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        snapshot = client.post(route + "/op/readProject", json={}).json()
        revision = snapshot["revision"]
        for field, invalid in (("knots", "linspace(-1, 1, 3)"), ("ratio", -1)):
            refused = client.post(f"{route}/op/readTrainAuthoring", json={
                "step": "train",
                "revision": revision,
                "change": {"field": f"/settings/prices/{field}", "value": invalid},
            })
            assert refused.status_code == 422, refused.text
            assert "files" not in refused.json()
            reason = refused.json()["refusals"][0]["detail"]
            assert reason and f"prices.{field}" not in reason
            assert step.read_bytes() == original

        for field, invalid in (("knots", "linspace(-1, 1, 3)"), ("ratio", -1)):
            seeded = json.loads(original)
            seeded["base"]["inline"]["settings"]["prices"][field] = invalid
            with changing(step):
                step.write_text(json.dumps(seeded))
            seeded_revision = client.post(route + "/op/readProject", json={}).json()["revision"]
            plan = whole_train_runs(client, "sequence-fixture", seeded_revision)["window_map"]
            assert not plan["requests"]
            problem, = (problem for problem in plan["problems"] if placed(problem, "step") == "train")
            assert placed(problem, "part")["part"] == "method"
            assert placed(problem, "part")["setting"] == f"prices.{field}"


@pytest.mark.usefixtures("reaching_python_task")
@pytest.mark.parametrize("schema", sorted(document_kinds()))
def test_each_registered_document_has_a_parsimonious_file(tmp_path, schema):
    assert schema in _DOCUMENT_FIXTURES, f"Register a document harness fixture for {schema}."
    document = RootDocument(schema=schema, label="Fixture", payload=_DOCUMENT_FIXTURES[schema])
    files = verify_parsimony(tmp_path, Project(documents={"fixture": document}))
    if schema == STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID:
        term = json.loads(files["documents/fixture.json"])["payload"]["terms"]["effort"]
        assert type(term["measure"]) is int and term["measure"] == 2


def test_a_presentation_stores_no_group_open_state():
    """Caught: whether a group is open is written to the project, so that opening one saves and makes a revision."""
    stored = deepcopy(parsimony.PRESENTATION)
    stored["groups"][0]["collapsed"] = True
    with pytest.raises(ValueError, match="collapsed"):
        PresentationDocument.model_validate(stored)


@pytest.mark.usefixtures("reaching_python_task")
def test_documents_name_only_the_store_objects_their_payloads_pin():
    """A Store report sees no gap for a document that names nothing, and a Loaded Model's model and weights as roots."""
    documents = {
        "model" if schema == STORED_MODEL_DOCUMENT_SCHEMA_ID else f"fixture-{index}": RootDocument(
            schema=schema, label=f"Fixture {index}", payload=payload,
        )
        for index, (schema, payload) in enumerate(_DOCUMENT_FIXTURES.items())
    }
    roots, errors = document_roots(Project(documents=documents), parsimony.regions)
    assert errors == ()
    loaded = next(name for name, document in documents.items() if document.schema_id == LOADED_MODEL_SCHEMA_ID)
    assert [
        (root.name, [(target.ref_kind, (target.object or target.tree.descriptor).sha256) for target in root.targets])
        for root in roots
    ] == [(f"document:{loaded}", [("object", _SHA), ("tree", "e" * 64)])]


def test_a_model_that_lists_trained_values_stores_the_list_as_written(tmp_path):
    payload = deepcopy(_MODEL)
    payload["interior"]["components"]["cell"] = {
        "kind": "leaf", "label": "Cell", "type": "feedbax.GRU",
        "fields": {"hidden_size": 4, "trainable": ["recurrent_kernel", "input_kernel"]},
    }
    document = RootDocument(schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, label="Fixture", payload=payload)
    files = verify_parsimony(tmp_path, Project(documents={"fixture": document}))
    stored = json.loads(files["documents/fixture.json"])["payload"]["interior"]["components"]["cell"]["fields"]
    assert stored["trainable"] == ["recurrent_kernel", "input_kernel"]


_STEP_KEEP = {
    "analyze": {"keep": False},
    "evaluate": {"keep": False, "keep_outputs": {"/v1/model/state/cell/hidden": True}},
}


@pytest.mark.parametrize("kind", get_args(StepKind.__value__))
def test_each_inline_step_has_a_parsimonious_file(tmp_path, kind):
    assert kind in _STEP_FIXTURES, f"Register an inline step harness fixture for {kind}."
    step = Step.model_validate({
        "kind": kind, "label": kind.title(), "base": {"inline": _STEP_FIXTURES[kind]},
        "group": ["Hold pilot", "Test bank", "Responses"],
    } | _STEP_KEEP.get(kind, {}))
    verify_parsimony(tmp_path, Project(steps={kind: step}))


@pytest.mark.parametrize("sequence", ["0..{last}", "linspace(1, 2, {count})"])
@pytest.mark.parametrize(("schema", "payload", "path", "expression"), [
    pytest.param(STORED_TASK_DOCUMENT_SCHEMA_ID, _TASK | {"variables": {"sample": {
        "label": "Sample", "type": {"base": "real"}, "value": None,
    }}}, ("variables", "sample", "value"), "choice({rule})", id="sequence-expression"),
    pytest.param(STORED_TASK_DOCUMENT_SCHEMA_ID, _TASK | {"validation_trials": {"reach": {
        "label": "Reach", "over": {"k": None},
    }}}, ("validation_trials", "reach", "over", "k"), "{rule}", id="trial-family"),
    pytest.param(STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, {"id": "score", "terms": {"effort": {
        "label": "Effort", "measure": "k", "over": {"k": None},
    }}}, ("terms", "effort", "over", "k"), "{rule}", id="objective-family"),
    pytest.param(SET_DOCUMENT_SCHEMA_ID, {"entries": {"shift": {
        "label": "Shift", "over": {"k": None},
    }}}, ("entries", "shift", "over", "k"), "{rule}", id="set-family"),
])
def test_rule_storage_grows_only_with_count_digits(tmp_path, schema, payload, path, expression, sequence):
    def write(count):
        authored = deepcopy(payload)
        rule = sequence.format(count=count, last=count - 1)
        reduce(getitem, path[:-1], authored)[path[-1]] = expression.format(rule=rule)
        document = RootDocument(schema=schema, label="Fixture", payload=authored)
        files = verify_parsimony(tmp_path, Project(documents={"fixture": document}))
        # The writer can wrap at 100 columns as the count gains digits.
        return canonical_json_v2_bytes(json.loads(files["documents/fixture.json"]))

    assert len(write(1000)) - len(write(10)) == 2


def test_set_fields_deltas_and_variant_refinements_are_parsimonious(tmp_path):
    project = Project.model_validate({
        "documents": {"perturbations": {
            "schema": "feedbax.set_document.v2",
            "label": "Perturbations",
            "payload": _DOCUMENT_FIXTURES["feedbax.set_document.v2"],
        }},
        "steps": {"train": {
            "kind": "train",
            "label": "Train",
            "base": {"inline": _STEP_FIXTURES["train"] | {"seed": 0}},
            "set_fields": {"perturbation": {
                "axis": {"set": "perturbations", "optional": False},
                "sampling": {"kind": "weighted", "weights": {"nominal": 2.0}, "none": 1.0},
                "condition": True,
            }},
            "deltas": [{
                "layer_id": "seed",
                "patches": [{"path": "seed", "value": 7}],
                "acknowledges_ancestor_paths": [],
                "schema_id": None,
                "schema_version": None,
            }],
            "sweep": {"axes": {"length": {"values": {"long": {
                "patches": {"training_config.n_batches": {"value": 4}},
            }}}}},
        }},
        "sweep": {"rows": {"longer": {"patches": {"steps.train.base.inline.training_config.n_batches": {"value": 5}}}}},
    })
    files = verify_parsimony(tmp_path, project)
    train = json.loads(files["steps/train.json"])
    assert train["base"]["inline"]["seed"] == 0
    assert train["set_fields"]["perturbation"]["condition"] is True
    assert json.loads(files["variants/longer.json"])["patches"]


def test_followed_bindings_and_input_patches_are_parsimonious(tmp_path):
    task = {"kind": "task", "source": {"document": "task"}}
    project = Project.model_validate({
        "documents": {"task": {"schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "label": "Task", "payload": _TASK}},
        "steps": {"analyze": {
            "kind": "analyze", "label": "Analyze", "base": {"inline": _ANALYSIS},
            "inputs": {
                "model": {"step": "train"}, "adversary": {"of": "model"},
                "states": {"of": "adversary", "input": "states"}, "task": task,
            },
            "sweep": {"axes": {"model": {"input": "model"}}, "exceptions": {"full": {
                "where": {"rule": "model=a"},
                "patches": {
                    "inputs.task": {"value": {"kind": "task", "source": {"document": "other"}}},
                    "operations.summary.params.ddof": {"value": {"of": "adversary", "value": "settings.ddof"}},
                },
            }}},
        }},
    })
    files = verify_parsimony(tmp_path, project)
    stored = json.loads(files["steps/analyze.json"])
    assert stored["inputs"]["adversary"] == {"of": "model"}


def test_listed_and_patched_document_subjects_are_parsimonious(tmp_path):
    def subject(document: str, **seed: int) -> dict:
        return {"kind": "initial_model", "source": {"document": document}} | seed

    def evaluate(binding, axis: dict) -> dict:
        return {
            "kind": "evaluate", "label": "Evaluate", "base": {"inline": _STEP_FIXTURES["evaluate"]},
            "inputs": {"subject": binding}, "sweep": {"axes": {"ensemble": axis}},
        }

    project = Project.model_validate({"steps": {
        "listed": evaluate([subject("light"), subject("heavy", seed=3)], {"input": "subject", "label": "Ensemble"}),
        "patched": evaluate(subject("light"), {"values": {
            "light": {}, "heavy": {"patches": {"inputs.subject": {"value": subject("heavy")}}},
        }}),
    }})
    files = verify_parsimony(tmp_path, project)
    assert json.loads(files["steps/listed.json"])["inputs"]["subject"][0] == subject("light")


def test_a_conditioned_update_axis_on_a_listed_subject_is_stored_as_written(tmp_path):
    def train(label: str) -> dict:
        return {"kind": "train", "label": label, "base": {"inline": _STEP_FIXTURES["train"]}}

    update = {"optional": True, "where": {"rule": "network=adversary"}, "checkpoint_rule": [{"at": 1}, {"at": 2}]}
    project = Project.model_validate({"steps": {
        "nominal": train("Nominal"), "adversary": train("Adversary"),
        "bank": {
            "kind": "evaluate", "label": "Bank", "base": {"inline": _STEP_FIXTURES["evaluate"]},
            "inputs": {"subject": [{"step": "nominal", "checkpoint": "last"}, {"step": "adversary", "checkpoint": "last"}]},
            "sweep": {"axes": {"network": {"input": "subject"}, "update": update}},
        },
    }})
    files = verify_parsimony(tmp_path, project)
    assert json.loads(files["steps/bank.json"])["sweep"]["axes"]["update"] == update


def test_a_step_based_on_another_stores_only_its_set_field_changes(tmp_path):
    field = {"axis": {"set": "perturbations"}, "sampling": {"kind": "weighted"}}
    project = Project.model_validate({
        "documents": {"perturbations": {
            "schema": "feedbax.set_document.v2", "label": "Perturbations",
            "payload": _DOCUMENT_FIXTURES["feedbax.set_document.v2"],
        }},
        "steps": {
            "train": {
                "kind": "train", "label": "Train", "base": {"inline": _STEP_FIXTURES["train"]},
                "set_fields": {"kept": field, "replaced": field, "removed": field},
            },
            "derived": {
                "kind": "train", "label": "Derived", "base": {"step": "train"},
                "set_fields": {"replaced": field | {"condition": True}, "removed": None},
            },
        },
    })
    observe = lambda project: {  # noqa: E731
        name: {axis: field.model_dump(mode="json") for axis, field in step_set_fields(project.steps, name).items()}
        for name in project.steps
    }
    files = verify_parsimony(tmp_path, project, observe=observe)
    assert json.loads(files["steps/derived.json"])["set_fields"]["removed"] is None
    assert list(observe(project)["derived"]) == ["kept", "replaced"]


def test_a_based_analyze_step_writes_keep_only_where_it_differs_from_its_base(tmp_path):
    project = Project.model_validate({"steps": {
        "analyze": {"kind": "analyze", "label": "Analyze", "base": {"inline": _ANALYSIS}, "keep": False},
        "inherits": {"kind": "analyze", "label": "Inherits", "base": {"step": "analyze"}},
        "differs": {"kind": "analyze", "label": "Differs", "base": {"step": "analyze"}, "keep": True},
        "follows": {"kind": "analyze", "label": "Follows", "base": {"step": "differs"}},
    }})
    observe = lambda project: {name: step_keep(project.steps, name) for name in project.steps}  # noqa: E731
    files = verify_parsimony(tmp_path, project, observe=observe)
    assert observe(project) == {"analyze": False, "inherits": False, "differs": True, "follows": True}
    assert json.loads(files["steps/differs.json"])["keep"] is True

    authored = json.loads(files["steps/inherits.json"])
    authored["keep"] = False
    restated = files | {"steps/inherits.json": json.dumps(authored).encode()}
    _, _, expected = read(restated, tmp_path, observe)
    with pytest.raises(AssertionError, match="repeats a default"):
        verify_essential_keys(restated, tmp_path, observe, expected)


@pytest.mark.parametrize(("member", "value"), [
    ("keep", False),
    ("/v1/model/state/", False),
    ("/v1/model/state/plant/", True),
    ("/v1/model/output/", False),
    ("summary", True),
])
def test_a_based_evaluate_writes_only_the_outputs_it_keeps_differently_from_its_base(tmp_path, member, value):
    """Catches a based Evaluate that restates its base's keep, one of its base's marked outputs, or what the kind
    keeps by default."""
    evaluate = {"kind": "evaluate", "base": {"inline": _STEP_FIXTURES["evaluate"]}}
    project = Project.model_validate({"steps": {
        "bank": evaluate | {"label": "Bank", "keep": False, "keep_outputs": {"/v1/model/state/plant/": True}},
        "hidden": {"kind": "evaluate", "label": "Hidden", "base": {"step": "bank"},
                   "keep_outputs": {"/v1/model/state/plant/vector": False, "/v1/model/carry/cell/": True}},
    }})
    observe = lambda project: {name: step_kept_outputs(project.steps, name) for name in project.steps}  # noqa: E731
    files = verify_parsimony(tmp_path, project, observe=observe)
    assert observe(project)["hidden"] == (False, {
        "/v1/model/state/plant/": True, "/v1/model/state/plant/vector": False, "/v1/model/carry/cell/": True,
    })

    authored = json.loads(files["steps/hidden.json"])
    if member == "keep":
        authored["keep"] = value
    else:
        authored["keep_outputs"][member] = value
    restated = files | {"steps/hidden.json": json.dumps(authored).encode()}
    _, _, expected = read(restated, tmp_path, observe)
    with pytest.raises(AssertionError, match="repeats a default"):
        verify_essential_keys(restated, tmp_path, observe, expected)


def test_sweep_patches_to_sets_in_trials_are_stored_as_written(tmp_path):
    use = {"axis": {"set": "perturbations"}, "sampling": {"kind": "weighted"}, "condition": "1 == 1"}
    project = Project.model_validate({
        "documents": {"perturbations": {
            "schema": "feedbax.set_document.v2", "label": "Perturbations",
            "payload": _DOCUMENT_FIXTURES["feedbax.set_document.v2"],
        }},
        "steps": {"train": {
            "kind": "train", "label": "Train", "base": {"inline": _STEP_FIXTURES["train"]},
            "set_fields": {"kept": use},
            "sweep": {
                "axes": {"bank": {"optional": True, "values": {"on": {
                    "patches": {"set_fields.added": {"value": use}},
                }}}},
                "exceptions": {"plain": {
                    "where": {"rule": "bank=on"}, "patches": {"set_fields.kept": {"op": "remove"}},
                }},
            },
        }},
    })
    files = verify_parsimony(tmp_path, project)
    sweep = json.loads(files["steps/train.json"])["sweep"]
    assert sweep["axes"]["bank"]["values"]["on"]["patches"]["set_fields.added"] == {"value": use}


def test_a_step_based_on_some_runs_of_another_stores_its_rule_as_written(tmp_path):
    project = Project.model_validate({"steps": {
        "train": {
            "kind": "train", "label": "Train", "base": {"inline": _STEP_FIXTURES["train"]},
            "sweep": {"axes": {"arm": {"values": {"a": {"patches": {"seed": {"value": 1}}}, "b": {}}}}},
        },
        "derived": {"kind": "train", "label": "Derived", "base": {"step": "train", "where": {"rule": " arm = b "}, "optional": True}},
        "plain": {"kind": "train", "label": "Plain", "base": {"step": "train", "optional": False}},
    }})
    files = verify_parsimony(tmp_path, project)
    assert json.loads(files["steps/derived.json"])["base"] == {"step": "train", "where": {"rule": " arm = b "}, "optional": True}
    assert json.loads(files["steps/plain.json"])["base"] == {"step": "train"}


def test_a_based_objective_retains_the_expression_and_default_it_writes(tmp_path):
    schema = STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
    term = deepcopy(_DOCUMENT_FIXTURES[schema]["terms"]["effort"])
    project = Project.model_validate({"documents": {
        "objective": {"schema": schema, "label": "Objective", "payload": _DOCUMENT_FIXTURES[schema]},
        "alternative": {"schema": schema, "label": "Alternative", "base": {"document": "objective"},
                        "differences": {"/terms/alternate": {"value": term}}},
    }})

    def observe(project: Project):
        document = compose_document(project.documents.get, "alternative", regions=parsimony.regions)
        return _meaning(document) if isinstance(document, RootDocument) else document

    files = verify_parsimony(tmp_path, project, observe=observe)
    derived = json.loads(files["documents/alternative.json"])
    assert derived["differences"]["/terms/alternate"]["value"] == term


@pytest.mark.usefixtures("reaching_python_task")
@pytest.mark.parametrize(("family", "name", "path", "value"), [
    ("documents", STORED_MODEL_DOCUMENT_SCHEMA_ID, ("payload", "interior", "components", "cell", "fields", "hidden_size"), 4),
    ("documents", "feedbax.spec.python_task", ("payload", "params", "x"), 0.15),
    ("documents", "feedbax.spec.training_document", ("payload", "settings", "grad_clip"), 1.0),
    ("documents", ANALYSIS_SCHEMA, ("payload", "operations", "summary", "params", "bounds_scale"), 1.0),
    ("documents", ANALYSIS_SCHEMA, ("payload", "operations", "inline", "base", "inline", "operations", "align", "params", "bounds_scale"), 1.0),
    ("documents", ANALYSIS_SCHEMA, ("payload", "operations", "named", "keep"), None),
    ("documents", STORED_FIGURE_DOCUMENT_SCHEMA_ID, ("payload", "theme"), "plotly_white"),
    ("steps", "synthesize", ("base", "inline", "settings"), {"value": 0.0}),
    ("steps", "evaluate", ("base", "inline", "params", "trial_policy"), "paired"),
    ("steps", "analyze", ("keep",), True),
])
def test_the_harness_refuses_a_restated_registry_default(tmp_path, family, name, path, value):
    if family == "documents":
        document = RootDocument(schema=name, label="Fixture", payload=_DOCUMENT_FIXTURES[name])
        project = Project(documents={"fixture": document})
    else:
        step = Step.model_validate({"kind": name, "label": "Fixture", "base": {"inline": _STEP_FIXTURES[name]}})
        project = Project(steps={"fixture": step})
    files = verify_parsimony(tmp_path, project)
    relative = f"{family}/fixture.json"
    authored = json.loads(files[relative])
    reduce(getitem, path[:-1], authored)[path[-1]] = value
    redundant = files | {relative: json.dumps(authored).encode()}
    _, _, expected = read(redundant, tmp_path, None)
    with pytest.raises(AssertionError, match="repeats a default"):
        verify_essential_keys(redundant, tmp_path, None, expected)


def test_stored_defaults_have_a_pinned_schema_contract():
    path = Path(__file__).resolve().parents[1] / "feedbax/contracts/stored_defaults_contract.json"
    assert canonical_json_v2_bytes(stored_defaults_manifest(application_registries())) == canonical_json_v2_bytes(json.loads(path.read_bytes()))


def test_a_based_figure_writes_one_layer_edit_and_keeps_member_order(tmp_path):
    schema = STORED_FIGURE_DOCUMENT_SCHEMA_ID
    keyed = partial(stored_keyed_collection, schema)
    base = stored_project_value(StoredFigureDocument.model_validate(_FIGURE))
    assert isinstance(base, dict)
    target = deepcopy(base)
    target["layers"]["bounds"]["encode"]["upper"] = "upper95"
    changes = diff(base, target, keyed_collection=keyed)
    assert list(changes) == ["/layers/bounds/encode/upper"]
    assert changes["/layers/bounds/encode/upper"].value == "upper95"
    reordered = base | {"layers": dict(reversed(list(base["layers"].items())))}
    ordering = diff(base, reordered, keyed_collection=keyed)
    assert list(ordering) == ["/layers"]
    assert ordering["/layers"].order == ["zero", "bounds", "mean"]

    later = deepcopy(base)
    later["layout"]["markers"]["title"] = "Crossings"
    later["layers"]["mean"]["encode"]["y"] = "average"
    for index in range(20):
        later["layers"][f"marker-{index}"] = deepcopy(later["layers"]["zero"])
    widened = deepcopy(later)
    widened["layers"]["bounds"]["encode"]["upper"] = "upper95"
    assert diff(later, widened, keyed_collection=keyed) == changes
    ordered = apply_differences(later, ordering, keyed_collection=keyed)
    assert list(ordered["layers"]) == ["zero", "bounds", "mean", *(f"marker-{index}" for index in range(20))]

    project = Project(documents={
        "reach-velocity": RootDocument(schema=schema, label="Reach velocity", payload=later | {"theme": "plotly_white"}),
        "with-bounds": BasedDocument(schema=schema, label="With bounds", base={"document": "reach-velocity"},
                                    differences=changes),
    })

    def observe(project):
        composed = compose_document(project.documents.get, "with-bounds", regions=parsimony.regions)
        if isinstance(composed, ProjectDiagnostic):
            return composed
        return StoredFigureDocument.model_validate(composed.payload).lower()

    files = verify_parsimony(tmp_path, project, observe=observe)
    assert "theme" not in json.loads(files["documents/reach-velocity.json"])["payload"]
    assert json.loads(files["documents/with-bounds.json"])["differences"] == {
        "/layers/bounds/encode/upper": {"value": "upper95"},
    }
    figure = observe(project)
    assert [panel.name for panel in figure.layout] == ["velocity", "markers"]
    assert [layer.name for layer in figure.layers] == [*later["layers"]]
    assert figure.layout[1].title == "Crossings"
    assert figure.layers[0].encode.y == "average"
    assert figure.layers[1].encode.upper == "upper95"


def test_refinement_keeps_the_default_an_author_explicitly_set(tmp_path):
    project = Project.model_validate({
        "steps": {
            "base": {"kind": "train", "label": "Base", "base": {"inline": {}}, "sweep": {
                "axes": {"treatment": {"values": {"one": {"label": "One"}}, "optional": True}},
            }},
            "child": {"kind": "train", "label": "Child", "base": {"step": "base"}, "sweep": {
                "axes": {"treatment": {"values": {"one": {"label": None}}, "optional": False}},
            }},
            "grandchild": {"kind": "train", "label": "Grandchild", "base": {"step": "child"},
                           "sweep": {"axes": {}}},
        },
        "sweep": {"rows": {"baseline": {"patches": {}}, "check": {"label": "Check"}}},
    })
    files = verify_parsimony(tmp_path, project)
    treatment = json.loads(files["steps/child.json"])["sweep"]["axes"]["treatment"]
    assert treatment["optional"] is False
    assert treatment["values"]["one"]["label"] is None
    assert "sweep" not in json.loads(files["steps/grandchild.json"])


def test_a_default_retains_its_presence_when_other_files_observe_it(tmp_path):
    project = Project.model_validate({
        "documents": {
            "base": {"schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "label": "Base", "payload": _TASK},
            "derived": {
                "schema": STORED_TASK_DOCUMENT_SCHEMA_ID, "label": "Derived", "base": {"document": "base"},
                "differences": {"/fixed_steps": {"op": "remove"}},
            },
        },
        "sweep": {"rows": {"longer": {"patches": {"documents.base.payload.fixed_steps": {"op": "replace", "value": 5}}}}},
    })

    def observe(project: Project):
        derived = compose_document(project.documents.get, "derived", regions=parsimony.regions)
        variants = _variants(project)
        changed = variants.get("longer")
        limit = changed.documents["base"].payload["fixed_steps"] if changed is not None else None
        return not isinstance(derived, ProjectDiagnostic), limit

    assert observe(project) == (True, 5)
    files = verify_parsimony(tmp_path, project, observe=observe)
    assert json.loads(files["documents/base.json"])["payload"]["fixed_steps"] is None


def test_based_and_variant_patches_read_stored_objective_expressions(tmp_path):
    schema = STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
    base = _DOCUMENT_FIXTURES[schema]
    terms = deepcopy(base["terms"])
    terms["effort"]["measure"] = "abs(-2)"
    path = "documents.base.payload.terms.effort.measure"
    project = Project.model_validate({
        "documents": {
            "base": {"schema": schema, "label": "Base", "payload": base},
            "derived": {
                "schema": schema, "label": "Derived", "base": {"document": "base"},
                "differences": {"/terms": {"value": terms}},
            },
        },
        "sweep": {"rows": {"larger": {"patches": {path: {"op": "replace", "value": 3}}}}},
    })
    def observe(project):
        derived = compose_document(project.documents.get, "derived", regions=parsimony.regions)
        variant = _variants(project).get("larger")
        varied = compose_document(variant.documents.get, "base", regions=parsimony.regions) if variant is not None else None
        return tuple(_meaning(value) if isinstance(value, RootDocument) else value for value in (derived, varied))

    derived, varied = observe(project)
    assert derived == _meaning(RootDocument(schema=schema, label="Derived", payload=base | {"terms": terms}))
    variant_terms = deepcopy(base["terms"])
    variant_terms["effort"]["measure"] = 3
    assert varied == _meaning(RootDocument(schema=schema, label="Base", payload=base | {"terms": variant_terms}))
    files = verify_parsimony(tmp_path, project, observe=observe)
    difference = json.loads(files["documents/derived.json"])["differences"]["/terms"]
    assert difference["value"] == terms
    assert json.loads(files["variants/larger.json"])["patches"][path]["value"] == 3


def test_project_numbers_round_trip_without_rounding_or_accepting_unsafe_integers():
    fields = {"near": 0.00030000000000000003, "large": 1e20, "whole_real": 1.0, "zero": -0.0, "flag": False}
    manifest = TextProjectManifest(schema_version="feedbax.project.v1", store="results", settings=fields)
    encoded = write_project_file(manifest, registries=parsimony.regions)
    reopened = TextProjectManifest.model_validate(json.loads(encoded))
    assert reopened.settings == fields
    assert type(reopened.settings["large"]) is float
    assert type(reopened.settings["whole_real"]) is int
    assert type(reopened.settings["zero"]) is int
    assert reopened.settings["flag"] is False
    assert write_project_file(reopened) == encoded

    invalid = manifest.model_copy(update={"settings": {"unsafe": 2**53}})
    with pytest.raises(CanonicalJsonError, match="integer must be between"):
        write_project_file(invalid)


def test_project_layout_counts_code_points_and_keeps_long_strings_intact():
    settings = {
        "matrix": [list(range(6)) for _ in range(6)],
        "filled": list(range(40)),
        "inline": ["λ" * 74],
        "long": "λ" * 110,
    }
    manifest = TextProjectManifest(schema_version="feedbax.project.v1", store="results", settings=settings)
    encoded = write_project_file(manifest, registries=parsimony.regions).decode()
    assert json.loads(encoded)["settings"] == settings
    assert list(json.loads(encoded)["settings"]) == list(settings)

    lines = encoded.splitlines()
    matrix_start = lines.index('    "matrix": [')
    assert lines[matrix_start + 7] == "    ],"
    filled_start = lines.index('    "filled": [')
    inline_start = next(index for index, line in enumerate(lines) if '"inline"' in line)
    assert inline_start - filled_start == 4
    assert len(lines[inline_start].encode()) > 100 >= len(lines[inline_start])
    assert [line.split('"')[1] for line in lines if len(line) > 100] == ["long"]


@pytest.mark.usefixtures("reaching_python_task")
@pytest.mark.parametrize(("schema", "path", "value"), [
    (STORED_MODEL_DOCUMENT_SCHEMA_ID, "/ports/outputs/aux", {"label": "Aux", "type": {}}),
    (STORED_TASK_DOCUMENT_SCHEMA_ID, "/validation_trials/first", {"label": "First"}),
    ("feedbax.spec.python_task", "/params/x", 0.3),
    (STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, "/terms/effort/weight", 3),
    ("feedbax.spec.training_document", "/settings/optimizer/type", "adabelief"),
    (LOADED_MODEL_SCHEMA_ID, "/weights/size_bytes", 55),
    ("feedbax.set_document.v2", "/entries/nominal/task_variables/gain", {"label": "Gain", "type": {"base": "real"}, "value": 1}),
    (ANALYSIS_SCHEMA, "/operations/summary/params/bounds_scale", 2),
    (STORED_FIGURE_DOCUMENT_SCHEMA_ID, "/layers/mean/style/opacity", 0.5),
    ("feedbax.report_document.v1", "/completeness", "allow_omissions"),
    ("subset", "/rule", "loss < 1"),
])
def test_each_registered_based_document_reads_defaults_without_rewriting_its_base(tmp_path, schema, path, value):
    base_payload = deepcopy(_DOCUMENT_FIXTURES[schema])
    if schema == "feedbax.spec.training_document":
        base_payload["settings"] = {}
    if schema == ANALYSIS_SCHEMA:
        base_payload["operations"]["summary"]["params"] = {}
    base = RootDocument(schema=schema, label="Base", payload=base_payload)
    configuration = ProjectConfiguration(project="fixture", store="results")
    before = dump_text_project(Project(documents={"base": base}), configuration, registries=parsimony.regions)
    canonical = parse_text_project_files(tmp_path, before).project
    canonical.documents["derived"] = BasedDocument(
        schema=schema, label="Derived", base={"document": "base"}, differences={path: {"value": value}},
    )
    files = dump_text_project(canonical, configuration, registries=parsimony.regions)
    assert files["documents/base.json"] == before["documents/base.json"]
    assert json.loads(files["documents/derived.json"])["differences"] == {path: {"value": value}}
    saved = parse_text_project_files(tmp_path, files).project
    document = compose_document(saved.documents.get, "derived", regions=parsimony.regions)
    assert isinstance(document, RootDocument), document
    assert reduce(getitem, json_pointer_parts(path), document.payload) == value


@pytest.mark.parametrize(("schema", "path"), [
    (STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, "/terms/missing/weight"),
    (LOADED_MODEL_SCHEMA_ID, "/archive/path"),
    ("feedbax.report_document.v1", "/blocks/0/markdown"),
    ("subset", "/clauses/0/noise"),
])
def test_based_defaults_do_not_create_missing_members_or_descend_into_atomic_arrays(schema, path):
    documents = {
        "base": RootDocument(schema=schema, label="Base", payload=_DOCUMENT_FIXTURES[schema]),
        "derived": BasedDocument(
            schema=schema, label="Derived", base={"document": "base"}, differences={path: {"value": {}}},
        ),
    }
    problem = compose_document(documents.get, "derived", regions=parsimony.regions)
    assert isinstance(problem, ProjectDiagnostic)
    assert problem.code == ResolutionCode.INVALID_DELTA


def test_based_default_objects_preserve_authored_overrides_through_a_chain():
    schema = "feedbax.spec.training_document"
    root = RootDocument(schema=schema, label="Base", payload={
        "method": _METHOD, "settings": {"optimizer": {"type": "adam", "b1": 0.8}}, "training_config": {},
    })
    first = BasedDocument(
        schema=schema, label="Rate", base={"document": "base"},
        differences={"/settings/optimizer/learning_rate/value": {"value": 0.003}},
    )
    second = BasedDocument(
        schema=schema, label="Momentum", base={"document": "rate"},
        differences={"/settings/optimizer/b2": {"value": 0.98}},
    )
    assert root.payload["settings"]["optimizer"] == {"type": "adam", "b1": 0.8}
    result = compose_document({"base": root, "rate": first, "momentum": second}.get, "momentum", regions=parsimony.regions)
    assert isinstance(result, RootDocument), result
    assert result.payload["settings"]["optimizer"] == {
        "type": "adam", "b1": 0.8, "b2": 0.98, "learning_rate": {"type": "constant_schedule", "value": 0.003},
    }


def test_known_analysis_defaults_do_not_resolve_opaque_operation_shapes():
    base = deepcopy(_ANALYSIS)
    operations = base["operations"]
    operations["summary"].pop("params")
    operations["unavailable"] = operations["summary"] | {"operation": "example.missing", "params": {"raw": 42}}
    documents = {
        "base": RootDocument(schema=ANALYSIS_SCHEMA, label="Base", payload=base),
        "known": BasedDocument(
            schema=ANALYSIS_SCHEMA, label="Known", base={"document": "base"},
            differences={"/operations/summary/params/bounds_scale": {"value": 2}},
        ),
        "unknown": BasedDocument(
            schema=ANALYSIS_SCHEMA, label="Unknown", base={"document": "base"},
            differences={"/operations/unavailable/params/filter/value": {"value": 2}},
        ),
    }
    composed = compose_document(documents.get, "known", regions=parsimony.regions)
    assert isinstance(composed, RootDocument), composed
    assert composed.payload["operations"]["summary"]["params"] == {"bounds_scale": 2}
    assert composed.payload["operations"]["unavailable"] == operations["unavailable"]
    problem = compose_document(documents.get, "unknown", regions=parsimony.regions)
    assert isinstance(problem, ProjectDiagnostic)
    assert problem.code == ResolutionCode.INVALID_DELTA


def test_a_based_type_switch_with_new_shape_replaces_the_typed_object():
    schema = "feedbax.spec.training_document"
    base = RootDocument(schema=schema, label="Base", payload={
        "method": _METHOD, "settings": {"optimizer": {"type": "adadelta"}}, "training_config": {},
    })
    optimizer = {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.002}}
    documents = {
        "base": base,
        "sibling-edits": BasedDocument(
            schema=schema, label="Sibling edits", base={"document": "base"}, differences={
                "/settings/optimizer/type": {"value": "adam"},
                "/settings/optimizer/learning_rate/value": {"value": 0.002},
            },
        ),
        "replacement": BasedDocument(
            schema=schema, label="Replacement", base={"document": "base"},
            differences={"/settings/optimizer": {"value": optimizer}},
        ),
    }
    problem = compose_document(documents.get, "sibling-edits", regions=parsimony.regions)
    assert isinstance(problem, ProjectDiagnostic)
    assert problem.code == ResolutionCode.INVALID_DELTA
    assert problem.document_path == "differences./settings/optimizer/learning_rate/value"
    result = compose_document(documents.get, "replacement", regions=parsimony.regions)
    assert isinstance(result, RootDocument), result
    assert result.payload["settings"]["optimizer"] == optimizer


def _machines(stored):
    return Machines.model_validate(stored).profiles(RUNPOD_PLATFORM)


def _side_run(stored):
    record = SideRunRecord.model_validate(stored)
    return record, record.id


_RECORD_FIXTURES = {
    MACHINES_SCHEMA: (_machines, lambda stored: Machines.model_validate(stored).stored(), {
        "schema_id": MACHINES_SCHEMA, "machines": {
            "runpod-rtx-4090": {"label": "RTX 4090", "gpu": "NVIDIA GeForce RTX 4090", "hourly_microusd": 700_000},
            "runpod-a40": {
                "label": "A40", "gpu": "NVIDIA A40", "hourly_microusd": 450_000, "maximum_microusd": 2_000_000,
                "compute_slots": 6,
            },
        },
    }),
    COLLECTION_LIST_SCHEMA: (
        CollectionList.model_validate, lambda stored: json.loads(CollectionList.model_validate(stored).stored()), {
            "schema_version": COLLECTION_LIST_SCHEMA, "store": "6d0e4a0e-8f0b-4c53-9d0e-0f6f0f2f8c11",
            "path": "/projects/reach/results", "keep": "none", "attempts": ["c" * 32], "objects": [_SHA],
            "leftovers": ["artifacts/sha256/aa/.partial.tmp"], "removals": ["d" * 64],
        },
    ),
    SIDE_RUN_SCHEMA: (_side_run, lambda stored: json.loads(SideRunRecord.model_validate(stored).stored()), {
        "schema_version": SIDE_RUN_SCHEMA, "step": "hold-adversary", "row": "window=random",
        "patches": {
            "training_config.replicates": {"value": 2}, "settings.optimizer.learning_rate.value": {"value": "2 * 1e-3"},
            "training_config.batch_size": {"op": "remove"}, "training_config.schedule": {"value": [1, 2], "op": "add"},
        },
        "note": "two replicates", "request_id": "train:" + "a" * 64, "revision": "b" * 64,
    }),
}
"""Files and Store records outside a project's documents: what each means, how it is written, and a fixture."""


@pytest.mark.parametrize("schema", sorted(_RECORD_FIXTURES))
def test_each_registered_record_is_parsimonious(schema):
    meaning, written, stored = _RECORD_FIXTURES[schema]
    expected = meaning(stored)
    assert written(stored) == stored
    for path in authored_key_paths(stored):
        try:
            changed = meaning(without_authored_key(stored, path))
        except ValueError:
            continue
        assert changed != expected, f"{schema} repeats a default at {path}"


def test_the_machine_document_writes_no_default():
    stored = _RECORD_FIXTURES[MACHINES_SCHEMA][2]
    restated = deepcopy(stored)
    restated["machines"]["runpod-rtx-4090"]["maximum_microusd"] = 700_000
    restated["machines"]["runpod-rtx-4090"]["compute_slots"] = GPU_COMPUTE_SLOTS
    assert Machines.model_validate(restated).stored() == stored


def test_a_side_run_writes_no_default():
    stored = _RECORD_FIXTURES[SIDE_RUN_SCHEMA][2]
    restated = deepcopy(stored)
    restated["patches"]["training_config.replicates"]["op"] = "replace"
    assert json.loads(SideRunRecord.model_validate(restated).stored()) == stored
    unnoted = {key: value for key, value in stored.items() if key != "note"}
    assert json.loads(SideRunRecord.model_validate(unnoted | {"note": None}).stored()) == unnoted


@pytest.mark.parametrize(("path", "value"), [(("guards", 0, "from"), 1), (("guards",), [])])
def test_a_train_steps_guards_are_parsimonious(tmp_path, path, value):
    guards = [{"holds": "train_loss < 50", "from": 3, "through": 9}, {"holds": "finite(train_loss)"}]
    step = Step.model_validate({
        "kind": "train", "label": "Train", "base": {"inline": _STEP_FIXTURES["train"]}, "guards": guards,
    })
    files = verify_parsimony(tmp_path, Project(steps={"train": step}))
    authored = json.loads(files["steps/train.json"])
    assert authored["guards"] == guards
    if path == ("guards",):
        del authored["guards"]
        files = verify_parsimony(tmp_path, Project(steps={"train": step.model_copy(update={"guards": ()})}))
        authored = json.loads(files["steps/train.json"])
    reduce(getitem, path[:-1], authored)[path[-1]] = value
    redundant = files | {"steps/train.json": json.dumps(authored).encode()}
    _, _, expected = read(redundant, tmp_path, None)
    with pytest.raises(AssertionError, match="repeats a default"):
        verify_essential_keys(redundant, tmp_path, None, expected)
