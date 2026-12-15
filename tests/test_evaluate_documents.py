"""An Evaluate step reads a Model and a Task document: its subject's, or one it names."""

from copy import deepcopy

import pytest

from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project_sweep import model_field_path
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import compile_project
from feedbax.contracts.project_resolution import ResolutionCode
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import authored_rollout_settings
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.compiler.model_document import complete_model_fields, lower_model_document
from feedbax.training.evaluation_variant import resolve_evaluation_variant
from feedbax.examples import load_shipped_projects
from tests.support.evaluate_documents import MASS, TASK, _based, _data, _model, _reads, with_mass, with_push
from tests.support.incremental_compile import Incremental
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries

# Request identities for the shipped point-mass fixture, with Model defaults filled and keyed Task trials.
# These witnesses hold the same changes expressed on the Evaluate step or in its Model and Task documents.
FEE = "train:52d8987cbf9cea9e6706ab37025a8b6d00c1063bd6f73cef8ba46ba0d1f6feec"
DEFAULT = "evaluate:9b08b1399117f5c5ff73b05a937ae72dd6f8f24c30f6d847f17347a79943e080"
FIELD_CHANGED = "evaluate:b99026aa87bd0662b19df421727068e36fe9dccb78d4ddc30c9a8d44ef27bd4f"
ATTACHMENT_ADDED = "evaluate:8e91d6e1ad2aec2c018cf968564584b0e8aeb85c5d6703d8af0136c9af878043"
# The replacement Task now pairs target_pos by stable ID without a generated override.
FEWER_CONDITIONS = "evaluate:a1f4e0298f52f28c32f5b9917efb41ca2c687df8eefddb0267a1dfdccefe47a9"
UNPAIRED_TASK = "Model input 'target_pos' needs a Task signal."


def _plan(data):
    return compile_project(Project.model_validate(data), application_registries())


def _ids(data):
    return {run.key.step: run.request_id for run in _plan(data).runs}


def _unrelated(data, name, content):
    data["documents"][name] = {"label": "Unrelated", "schema": data["documents"]["model"]["schema"], "payload": content}


def _lowered(model):
    components = application_registries().components
    return lower_model_document(complete_model_fields(model.with_keyed_root_ports(), components), components).graph


def _content(graph):
    """A lowered graph's content; the order its wires are listed in says nothing."""
    return graph.model_dump(mode="json", exclude={"wires", "subgraphs"}) | {
        "wires": {wire.authored_id(): wire.model_dump(mode="json") for wire in graph.wires},
        "subgraphs": {name: _content(child) for name, child in (graph.subgraphs or {}).items()},
    }


def _evaluated(plan, step="check"):
    """Each of the step's rows with the graph its request rolls out: its subject's, with the request's variation."""
    graphs = {}
    for run in plan.runs:
        if run.key.step != step:
            continue
        assert not run.problems, run.problems
        request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
        (subject,) = request.inputs["subject"]
        producer = decode_request(plan.requests[subject.reference.request_id], plan.documents.__getitem__).spec
        documents = producer.trial_documents.product_documents()
        evaluated = resolve_evaluation_variant(
            _lowered(documents.model), documents.task, authored_rollout_settings(request.spec.params).variation,
            components=application_registries().components,
        ).graph
        graphs[run.key.row] = _content(evaluated)
    return graphs


def _own(content):
    """The graph of a Model document's own content."""
    return _content(_lowered(StoredModelDocument.model_validate(content).lower(application_registries().components)))


def _model_problems(plan):
    assert all(
        (problem.code, problem.path) == (ResolutionCode.INVALID_PAYLOAD, "payload.trial_documents.model")
        for problem in plan.diagnostics
    ), plan.diagnostics
    return {(problem.step, problem.row): problem.detail for problem in plan.diagnostics}


@pytest.mark.parametrize("trial_set", [{"kind": "every_condition"}, {"kind": "conditions", "ids": ["reach"]}])
def test_plan_and_requests_keep_a_crossed_validation_rule_compact(monkeypatch, trial_set):
    from feedbax.contracts import _request_codec, request_identity
    from feedbax.tasks import document as task_runtime
    from tests.support.document_train_pair import authored_documents, document_project

    compile_expression = task_runtime.compile_expression
    encode_node = _request_codec.encode

    def measure(draw_end, expected_trials):
        raw = document_project(authored_documents(), evaluation=True)
        raw["documents"]["task"]["payload"]["validation_trials"] = {"reach": {
            "label": "Reach",
            "over": {"direction": "100..101", "draw": f"100..{draw_end}"},
            "variables": {"start": "polar(0.1 m, (direction - 100) * 45°)"},
            "epoch_steps": {"hold": 2},
        }}
        raw["documents"]["bank"] = {"label": "Bank", "schema": "feedbax.set_document.v2", "payload": {
            "entries": {"first": {"label": "First"}, "second": {"label": "Second"}},
        }}
        evaluate = raw["steps"]["baseline"]
        evaluate["set_fields"] = {"bank": {"axis": {"set": "bank"}, "sampling": {"kind": "listed"}}}
        evaluate["base"]["inline"]["params"]["trial_set"] = trial_set
        expression_calls = codec_nodes = 0

        def count_expression(*args, **kwargs):
            nonlocal expression_calls
            expression_calls += 1
            return compile_expression(*args, **kwargs)

        def count_node(*args, **kwargs):
            nonlocal codec_nodes
            codec_nodes += 1
            return encode_node(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(task_runtime, "compile_expression", count_expression)
            patch.setattr(_request_codec, "encode", count_node)
            patch.setattr(request_identity, "encode", count_node)
            plan = _plan(raw)
        assert not plan.diagnostics, plan.diagnostics
        train, evaluate = plan.runs
        assert (train.kind, evaluate.kind) == ("train", "evaluate")
        assert len(evaluate.trial_names) == expected_trials
        return expression_calls, codec_nodes, len(plan.requests[train.request_id]), len(plan.requests[evaluate.request_id])

    # The request codec projects each absent value once per process, so a plan of other members pays that first.
    measure(102, 12)
    small, large = measure(101, 8), measure(227, 512)
    assert small == large, (small, large)


def test_a_change_held_in_a_document_gives_the_ids_of_the_change_stored_on_the_step():
    for change, expected in ((lambda payload: with_mass(payload, 2.0), FIELD_CHANGED), (with_push, ATTACHMENT_ADDED)):
        data = _data()
        _based(data, "model-2", change(_model(data)))
        _reads(data, "check", "model", "model-2")
        assert _ids(data) == {"fee": FEE, "check": expected}


def test_the_subject_documents_or_an_unchanged_variant_give_the_default_ids():
    data = _data()
    assert _ids(data) == {"fee": FEE, "check": DEFAULT}
    _reads(data, "check", "model", "model")
    assert _ids(data) == {"fee": FEE, "check": DEFAULT}
    _based(data, "model-2", _model(data))
    _reads(data, "check", "model", "model-2")
    assert _ids(data) == {"fee": FEE, "check": DEFAULT}


def test_evaluate_task_replacement_compares_epoch_lengths_on_the_subject_clock():
    data = _data()
    end = data["documents"][TASK]["payload"]["epochs"]["move"]["end"]
    end["length"] = "60 st"
    original = _ids(data)

    replacement = deepcopy(data["documents"][TASK])
    data["documents"]["check-task"] = replacement
    _reads(data, "check", "task", "check-task")
    end = replacement["payload"]["epochs"]["move"]["end"]
    end["length"] = "0.6 s"
    assert _ids(data) == original

    end["length"] = "0.59 s"
    shorter = _ids(data)
    assert shorter["fee"] == original["fee"]
    assert shorter["check"] != original["check"]


def test_renaming_validation_trial_labels_keeps_train_and_evaluate_requests_current():
    data = _data()
    expected = _ids(data)
    assert expected.keys() == {"fee", "check"}
    task = data["documents"][TASK]["payload"]
    member = next(iter(task["validation_trials"]))
    renamed = deepcopy(task)
    renamed["validation_trials"][member]["label"] = "Evaluation reach"
    _based(data, "renamed-check-task", renamed, base=TASK)
    _reads(data, "check", "task", "renamed-check-task")
    task["validation_trials"][member]["label"] = "Training reach"

    assert _ids(data) == expected


def test_an_evaluation_names_the_documents_it_reads_and_reads_its_subjects_as_a_follower():
    data = _data()
    plan = _plan(data)
    check = next(row for row in plan.rows if row.key.step == "check")
    assert dict(check.document_ids) == {
        "payload.trial_documents.model": "model", "payload.trial_documents.task": TASK,
    }
    assert {"model", TASK} <= check.document_uses
    assert "check" not in plan.document_users("default", "model")

    _based(data, "model-2", with_push(_model(data)))
    _reads(data, "check", "model", "model-2")
    plan = _plan(data)
    check = next(row for row in plan.rows if row.key.step == "check")
    assert check.document_ids["payload.trial_documents.model"] == "model-2"
    assert plan.document_users("default", "model-2") == {"check"}
    assert "check" not in plan.document_users("default", TASK)


@pytest.mark.parametrize("values", [
    {"path": model_field_path(ModelAddress.model_validate(MASS)), "values": [1.5, 3.0]},
    {"values": {
        "first": {}, "second": {"patches": {"trial_documents.model": {"value": {"document": "model-3"}}}},
    }},
], ids=["field", "document"])
def test_an_evaluation_runs_its_named_model_whatever_its_subjects_sweep_changed(values):
    """Caught: a subject's swept field, or the document its sweep value picks, kept in a Model the Evaluate names."""
    data = _data()
    data["steps"]["fee"]["sweep"] = {"axes": {"trained": values}}
    data["steps"]["check"]["sweep"] = {"axes": {"trained": {"input": "subject"}}}
    _based(data, "model-2", with_push(_model(data)))
    _based(data, "model-3", with_mass(_model(data), 3.0))
    _reads(data, "check", "model", "model-2")
    plan = _plan(data)
    assert not plan.diagnostics, plan.diagnostics
    graphs = _evaluated(plan)
    own = _own(with_push(_model(data)))
    assert len(graphs) == 2 and all(graph == own for graph in graphs.values())
    trained = {
        decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
        .spec.trial_documents.model.interior.components["plant"].fields["mass"]
        for run in plan.runs if run.kind == "train"
    }
    assert len(trained) == 2 and 3.0 in trained


def test_naming_the_unchanged_model_undoes_the_subjects_change_as_stating_the_reverse_does():
    data = _data()
    _based(data, "model-3", with_mass(_model(data), 3.0))
    _reads(data, "fee", "model", "model-3")
    _reads(data, "check", "model", "model")
    named = _plan(data)
    assert _evaluated(named) == {"default": _own(_model(data))}
    _based(data, "reversed", with_mass(_model(data), 1.0))
    data["documents"]["reversed"] |= {
        "base": {"document": "model-3"},
        "differences": {"/interior/components/plant/fields/mass": {"value": 1.0}},
    }
    _reads(data, "check", "model", "reversed")
    assert _ids(data) == {run.key.step: run.request_id for run in named.runs}


def test_evaluate_ungroup_eligibility_reads_the_selected_axis_model(tmp_path):
    """Catch a selected Model value inheriting the trained Model's Ungroup verdict."""
    from fastapi.testclient import TestClient

    from feedbax.web.app import create_app
    from feedbax.web.services.project_folder import ProjectFolderService

    data = _data()
    data["steps"]["fee"]["label"] = "Training source"
    wrapper = "idle-wrapper"
    data["documents"]["model"]["payload"]["interior"]["components"][wrapper] = {
        "kind": "composite", "label": "Idle wrapper",
        "ports": {"inputs": {"in": {"label": "In", "type": {}}}}, "interior": {},
    }
    _reads(data, "check", "model", "model")
    default = f"trial_documents.model.interior.components.{wrapper}.ports.inputs.in.default"
    data["steps"]["check"]["sweep"] = {"axes": {"model-choice": {"values": {
        "open": {},
        "blocked": {"patches": {default: {"op": "add", "value": {"value": 1.0}}}},
    }}}}
    folders = ProjectFolderService(tmp_path, application_registries())
    project = "ungroup-axis-value"
    save_project(folders.root / project, Project.model_validate(data))
    snapshot = folders.read(project)
    address = {"composites": [], "element": {"kind": "component", "id": wrapper}}

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        def reason(value):
            response = client.post(f"/api/projects/{project}/model/evaluate-model", json={
                "revision": snapshot.revision,
                "run": {"variant": "default", "step": "check", "row": f"model-choice={value}"},
                "scope": {"kind": "axis_value", "axis": "model-choice", "value": value},
            })
            assert response.status_code == 200, response.text
            state = response.json()
            assert state["source"] == {
                "kind": "trained", "reference": {"kind": "step", "key": "fee"}, "name": "Training source",
            }
            assert state["resolved_model"] is not None, state["problems"]
            assert wrapper in state["resolved_model"]["interior"]["components"]
            return next(item["reason"] for item in state["ungroup"] if item["address"] == address)

        assert reason("open") is None
        assert reason("blocked") == "Ungroup would remove an unconnected defaulted input"


def test_an_unrelated_model_runs_with_the_request_the_same_content_gives_as_a_based_document():
    data = _data()
    for content, expected in ((_model(data), DEFAULT), (with_push(_model(data)), ATTACHMENT_ADDED)):
        _unrelated(data, "unrelated", content)
        _reads(data, "check", "model", "unrelated")
        plan = _plan(data)
        assert not plan.diagnostics, plan.diagnostics
        assert {run.key.step: run.request_id for run in plan.runs} == {"fee": FEE, "check": expected}
        assert _evaluated(plan) == {"default": _own(content)}


def _other_key(interior):
    interior["components"]["cell-2"] = interior["components"].pop("cell")
    for wire in interior["wires"].values():
        for end in (wire["source"], wire["target"]):
            if end.get("component") == "cell":
                end["component"] = "cell-2"


def _other_type(interior):
    interior["components"]["readout"] = {
        "kind": "leaf", "label": "Motor command", "type": "feedbax.MatrixGain",
        "fields": {"gain": {"kind": "parameter", "outputs": 2}},
    }


def _other_shape(interior):
    interior["components"]["cell"]["fields"]["hidden_size"] = 6


def _second_readout(interior):
    interior["components"]["spare"] = {
        "kind": "leaf", "label": "Spare", "type": "feedbax.Linear", "fields": {"output_size": 2},
    }
    interior["wires"]["to-spare"] = {
        "source": {"owner": "component", "component": "cell", "port": "output"},
        "target": {"owner": "component", "component": "spare", "port": "input"},
    }


@pytest.mark.parametrize(("change", "detail"), [
    (_other_key, "No place for Recurrent controller."),
    (_other_type, "Motor command is another type of component here."),
    (_other_shape, "The values of Recurrent controller have other shapes here."),
    (_second_readout, "No values for Spare."),
])
def test_a_named_model_the_trained_values_do_not_fit_is_the_evaluations_problem(change, detail):
    """Caught: trained values placed by type, structure or label, or a learned component left at its initialization."""
    data = _data()
    content = _model(data)
    change(content["interior"])
    _unrelated(data, "unrelated", content)
    _reads(data, "check", "model", "unrelated")
    plan = _plan(data)
    assert [run.key.step for run in plan.runs] == ["fee"]
    assert _model_problems(plan) == {("check", "default"): detail}
    assert {problem.document for problem in plan.diagnostics} == {"unrelated"}


def test_only_the_rows_whose_swept_shape_does_not_fit_have_the_problem():
    data = _data()
    _reads(data, "check", "model", "model")
    data["steps"]["check"]["sweep"] = {"axes": {
        "hidden": {"path": "{component.cell.fields.hidden_size}", "values": [4, 6]},
    }}
    plan = _plan(data)
    assert len(_evaluated(plan)) == 1
    assert list(_model_problems(plan).values()) == ["The values of Recurrent controller have other shapes here."]


def test_a_synthesized_controller_fits_the_model_with_its_structure_and_keeps_the_ids_of_its_own_model():
    """Caught: an Evaluate of a controller that its Model has no place for rolled out in the producer's Model."""
    data = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    observer = data["documents"]["point-mass-controller"]
    synthesize, evaluate = (data["steps"][name] for name in ("synthesize-controller", "controller-reaches"))
    synthesize["base"]["inline"]["target"] = {"composites": [], "element": {"kind": "component", "id": "controller"}}
    data["steps"] = {"synthesize-controller": synthesize, "check": evaluate}
    ids = _ids(data)

    history = deepcopy(observer["payload"])
    controller = history["interior"]["components"]["controller"]
    controller["label"] = "History Controller"
    kept = controller["interior"]["wires"]
    controller["interior"] = {
        "components": {"F": {
            "kind": "leaf", "label": "Feedback history", "type": "feedbax.HistoryGain",
            "fields": {"gain": {"kind": "parameter", "outputs": 2, "steps": 60}},
        }},
        "wires": {
            "read": {"source": {"owner": "inputs", "port": "measurement"},
                     "target": {"owner": "component", "component": "F", "port": "input"}},
            "write-command": {"source": {"owner": "component", "component": "F", "port": "output"},
                              "target": kept["write-command"]["target"]},
        },
    }
    del controller["ports"]["outputs"]["estimate"], history["ports"]["outputs"]["estimate"]
    del history["interior"]["wires"]["estimate"]
    data["documents"]["history"] = {"label": "History", "schema": observer["schema"], "payload": history}
    _reads(data, "check", "model", "history")
    plan = _plan(data)
    assert [run.key.step for run in plan.runs] == ["synthesize-controller"]
    assert _model_problems(plan) == {("check", "default"): "No place for Linear Controller · State transition."}

    _reads(data, "check", "model", "point-mass-controller")
    assert _ids(data) == ids

    inside = deepcopy(observer["payload"])
    inside["interior"]["components"]["controller"]["interior"]["wires"]["feedback-sign"]["attachments"] = {
        "half": {"kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.5}}},
    }
    data["documents"]["inside"] = {"label": "Inside", "schema": observer["schema"], "payload": inside}
    _reads(data, "check", "model", "inside")
    plan = _plan(data)
    assert not plan.diagnostics, plan.diagnostics
    assert _evaluated(plan) == {"default": _own(inside)}


def test_an_evaluation_runs_its_named_model_whichever_document_its_subject_was_trained_on():
    data = _data()
    _based(data, "model-2", with_push(_model(data)))
    _based(data, "model-3", with_mass(_model(data), 3.0))
    _reads(data, "check", "model", "model-2")
    requests = {}
    for document in ("model-3", "model"):
        _reads(data, "fee", "model", document)
        plan = _plan(data)
        assert _evaluated(plan) == {"default": _own(with_push(_model(data)))}
        check = next(run for run in plan.runs if run.key.step == "check")
        spec = decode_request(plan.requests[check.request_id], plan.documents.__getitem__).spec
        requests[document] = {name: value for name, value in spec.params.items() if name != "variation"}
    assert requests["model-3"] == requests["model"]
    assert _ids(data) == {"fee": FEE, "check": ATTACHMENT_ADDED}


def test_an_incremental_plan_follows_the_documents_an_evaluation_reads():
    data = _data()
    _based(data, "model-2", with_push(_model(data)))
    _reads(data, "check", "model", "model-2")
    incremental = Incremental()
    incremental(Project.model_validate(data), application_registries())
    for change in (
        lambda: with_mass(data["documents"]["model"]["payload"], 3.0),
        lambda: _based(data, "model-3", with_mass(_model(data), 4.0)) or _reads(data, "fee", "model", "model-3"),
        lambda: data["documents"]["model-2"].update(base={"document": "model-3"}),
    ):
        change()
        project = Project.model_validate(data)
        assert {run.key.step: run.request_id for run in incremental(project, application_registries()).runs} == {
            run.key.step: run.request_id for run in compile_project(project, application_registries()).runs
        }


def test_a_task_document_replaces_the_subjects_task_unless_it_holds_the_same_content():
    data = _data()
    data["documents"]["task-2"] = deepcopy(data["documents"][TASK])
    _reads(data, "check", "task", "task-2")
    assert _ids(data) == {"fee": FEE, "check": DEFAULT}

    shorter = data["documents"]["task-2"]["payload"]
    shorter["validation_trials"].popitem()
    plan = _plan(data)
    assert {run.key.step: run.request_id for run in plan.runs} == {"fee": FEE, "check": FEWER_CONDITIONS}
    request = decode_request(plan.requests[FEWER_CONDITIONS], plan.documents.__getitem__)
    assert request.inputs["subject"][0].reference.request_id == FEE
    assert request.spec.params["trial_set"] == {"kind": "every_condition"}
    check = next(run for run in plan.runs if run.key.step == "check")
    assert check.evaluation_trials == tuple(shorter["validation_trials"])

    shorter["validation_trials"] = deepcopy(data["documents"][TASK]["payload"]["validation_trials"])
    del shorter["signals"]["target_pos"]
    plan = _plan(data)
    assert not plan.diagnostics
    check = next(run for run in plan.runs if run.key.step == "check")
    assert check.document_ids["payload.trial_documents.task"] == "task-2"
    assert [(problem.path, problem.detail) for problem in check.problems] == [("/trial_documents/task", UNPAIRED_TASK)]


def test_a_continuation_reads_a_variant_made_in_an_evaluation():
    data = _data()
    del data["steps"]["check"]
    _based(data, "model-2", with_push(_model(data)))
    continuation = deepcopy(data["steps"]["fee"])
    continuation["base"]["inline"]["checkpoint_initialization"] = "initialize_from"
    continuation["inputs"] = {"checkpoint": {"step": "fee", "checkpoint": "last"}}
    data["steps"]["cont"] = continuation
    _reads(data, "cont", "model", "model-2")
    plan = _plan(data)
    assert not plan.diagnostics
    run = next(run for run in plan.runs if run.key.step == "cont")
    assert run.inputs["checkpoint"].member.reference.request_id == FEE
    spec = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
    assert [attachment.id for attachment in spec.trial_documents.model.interior.wires["drive"].attachments] == ["push"]
