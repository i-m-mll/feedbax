"""Builders shared by the tests of evaluate documents."""

from copy import deepcopy

from feedbax.compiler.model_document import complete_model_fields, lower_model_document
from feedbax.contracts.project import Project, diff
from feedbax.contracts.project_resolution import ResolutionCode
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import authored_rollout_settings
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.planner.project_plan import compile_project
from feedbax.training.evaluation_variant import resolve_evaluation_variant
from tests.support.application_registry import application_registries
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project

TASK = "simple-reaches-task"


MASS = {"composites": [], "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]}}


PUSH = {"kind": "intervention", "id": "push", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.5}}}


def _data():
    data = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    data["documents"]["model"] = data["documents"].pop("point-mass")
    fee = data["steps"].pop("train")
    fee["base"]["inline"]["seed"] = 0
    fee["base"]["inline"]["trial_documents"]["model"] = {"document": "model"}
    data["steps"] = {"fee": fee, "check": managed_evaluation_step("fee")}
    return data


def _model(data, name="model"):
    return deepcopy(data["documents"][name]["payload"])


def with_mass(payload, mass):
    payload["interior"]["components"]["plant"].setdefault("fields", {})["mass"] = mass
    return payload


def with_push(payload):
    payload["interior"]["wires"]["drive"]["attachments"] = {
        PUSH["id"]: {key: deepcopy(value) for key, value in PUSH.items() if key != "id"},
    }
    return payload


def _based(data, name, content, base="model"):
    data["documents"][name] = {
        "label": "Document",
        "schema": data["documents"][base]["schema"], "base": {"document": base},
        "differences": {
            path: value.model_dump(mode="json") for path, value in diff(_model(data, base), content).items()
        },
    }


def _reads(data, step, role, document):
    data["steps"][step]["base"]["inline"].setdefault("trial_documents", {})[role] = {"document": document}


def _plan(data):
    return compile_project(Project.model_validate(data), application_registries())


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
