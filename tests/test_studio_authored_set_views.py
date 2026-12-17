"""Task and Model authoring answer from the same authored Set campaign."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import Product, TerminalTrainSubject
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.model_occurrence import graph_leaf_specs
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import BaseReaders, TerminalTrainSource, compose_document
from feedbax.contracts.project_sweep import model_field_path
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.planner.project_plan import compile_project
from feedbax.web.app import create_app
from tests.support.saved_project import save_project
from web.e2e.studio.fixtures.canonical_train import hold_campaign_files, successor_file
from tests.support.application_registry import application_registries


@pytest.fixture
def campaign(tmp_path, request):
    files = hold_campaign_files()
    documents = {file["id"]: file["document"] for file in files if file["kind"] == "document"}
    steps = {file["id"]: file["step"] for file in files if file["kind"] == "step"}
    if getattr(request, "param", None) == "swept":
        swept = deepcopy(steps["train"])
        swept["label"] = "Swept training"
        placement = swept.pop("set_fields")["kicks"]
        swept["sweep"] = {"axes": {"kicks": placement["axis"]}}
        steps["swept"] = swept
    if getattr(request, "param", None) == "evaluate-sets":
        steps["kick-check"]["set_fields"] = {
            "kick-bank": {"axis": {"set": "command-kicks"}, "sampling": {"kind": "listed"}},
        }
    project = Project.model_validate({"documents": documents, "steps": steps})
    save_project(tmp_path / "hold-campaign", project)
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        snapshot = client.app.state.project_folders.read("hold-campaign")
        authored_model = compose_document(snapshot.project.documents.get, "heavy-point-mass").payload
        entries = snapshot.project.documents["command-kicks"].payload["entries"]
        unbound = snapshot.project.documents["level-task"].base.document
        yield client, snapshot.revision, unbound, authored_model, entries


def _post(view, step, campaign, *, row="default", **kwargs):
    client, revision, *_ = campaign
    response = client.post(f"/api/projects/hold-campaign/op/{view}", json={
        "revision": revision, "run": {"variant": "default", "step": step, "row": row}, **kwargs,
    })
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("step", ["train", "kick-check"])
def test_task_choices_pair_without_generated_set_inputs(campaign, step):
    view = _post("readTrialAuthoring", step, campaign)
    assert not view["problems"], view["problems"]
    choices = {choice["document"]: choice["problem_indices"] for choice in view["tasks"]}
    assert choices[view["task_document"] or "level-task"] == []
    index, = choices[campaign[2]]
    (problem,) = view["task_problems"]
    assert view["task_problems"][index] == problem
    assert "Level" in problem["reason"]
    assert "set-" not in problem["reason"]
    assert problem["path"][:2] == ["model", "inputs"]
    assert ModelAddress.from_text(problem["path"][-1]).element.end.port == "level"


def _model_keys(model):
    interior = model["interior"]
    branches = {
        key: _model_keys(component)
        for key, component in interior.get("components", {}).items() if component["kind"] == "composite"
    }
    return set(interior.get("components", {})), set(interior.get("wires", {})), branches


@pytest.mark.parametrize("step", ["train", "kick-check"])
def test_task_and_model_project_the_authored_model_members(campaign, step):
    *_prefix, authored, _entries = campaign
    view = _post("readTrialAuthoring", step, campaign)
    inputs = authored["ports"]["inputs"]
    assert [(port["id"], port["name"]) for port in view["inputs"]] == [
        (id, port["label"]) for id, port in inputs.items()
    ]
    assert {output["address"]["element"]["end"]["port"] for output in view["outputs"]} == set(authored["ports"]["outputs"])
    model = _post("readModelProjection", step, campaign, document="heavy-point-mass")
    assert _model_keys(model["resolved_model"]) == _model_keys(authored)
    ports = [
        place["element"]["end"] for port in model["ports"] if not (place := port["address"]).get("composites")
        and place["element"]["kind"] == "port"
    ]
    assert {port["port"] for port in ports if port["owner"] == "inputs"} == set(inputs)
    assert {bound["element"]["end"]["port"] for bound in model["task_inputs"]} == set(inputs)
    assert {signal["id"] for signal in model["task_signals"]} == set(view["task"]["signals"])
    assert all("set-" not in text for text in model["address_texts"].values())
    assert all(
        "set-" not in name["id"] for site in view["sites"].values() for name in site["names"]
        if "set_entry" not in name
    )


@pytest.mark.parametrize(("step", "row", "local_axis", "origins", "campaign"), [
    ("train", "default", "kicks", {"kicks": ("train", ("drift", "pulse"))}, None),
    ("kick-check", "default", None, {}, None),
    ("kick-check", "default", "kick-bank", {"kick-bank": ("kick-check", ("drift", "pulse"))}, "evaluate-sets"),
    ("swept", "kicks=pulse-x-minus", None, {"kicks": ("swept", ("pulse",))}, "swept"),
], indirect=["campaign"])
def test_set_variables_carry_the_label_of_their_authored_entry(campaign, step, row, local_axis, origins):
    *_prefix, authored = campaign
    view = _post("readTrialAuthoring", step, campaign, row=row)
    assert [placement["axis"] for placement in view["set_fields"]] == ([local_axis] if local_axis else [])
    for placement in view["set_fields"]:
        for entry in placement["entries"]:
            key = entry["entry"]
            assert entry["label"] == (authored[key]["label"] if key is not None else None)
            assert entry.get("member_count") == (4 if key == "pulse" else None)
    variables = {}
    for variable in view["variables"]:
        if (origin := variable.get("set_entry")) is None:
            continue
        key = (origin["axis"], origin["entry"], origin["variable"])
        assert key not in variables
        variables[key] = variable["id"]
        entry = authored[origin["entry"]]
        assert origin["step"] == origins[origin["axis"]][0]
        assert variable["name"] == entry["task_variables"][origin["variable"]]["label"]
        assert origin["label"] == entry["label"]
        assert origin["member_count"] == (4 if origin["entry"] == "pulse" else None)
        assert view["task"]["variables"][variable["id"]]["label"] == variable["name"]
    assert variables.keys() == {
        (axis, entry, variable) for axis, (_, entries) in origins.items()
        for entry in entries for variable in authored[entry]["task_variables"]
    }
    if step == "swept":
        model = _post("readModelProjection", step, campaign, document="heavy-point-mass", row=row)["resolved_model"]
        assert set(model["interior"]["wires"]["drive"]["attachments"]) == {"kick-pulse"}
    for site in view["sites"].values():
        for named in site["names"]:
            if (origin := named.get("set_entry")) is not None:
                key = (origin["axis"], origin["entry"], origin["variable"])
                assert variables[key] == named["id"]
                variable = next(value for value in view["variables"] if value["id"] == named["id"])
                assert origin == {key: variable["set_entry"][key] for key in (
                    "step", "axis", "set", "entry", "variable",
                )}


@pytest.mark.parametrize("campaign", ["evaluate-sets"], indirect=True)
@pytest.mark.parametrize("store", ["set_entry", "selected_readers"])
def test_editing_an_evaluate_set_variable_respects_the_chosen_readers(campaign, store):
    view = _post("readTrialAuthoring", "kick-check", campaign)
    local = next(variable for variable in view["variables"] if (
        (origin := variable.get("set_entry")) is not None
        and origin["step"] == "kick-check" and origin["entry"] == "pulse"
    ))
    change = {
        "kind": "expression", "path": f"/task/variables/{local['id']}/value",
        "edit": {"kind": "text", "text": "0.7 * sign * axis"},
    }
    prepared = _post("readTrialAuthoring", "kick-check", campaign, change=change)
    assert not prepared["files"] and not prepared["created"]
    choices = {choice["kind"]: choice for choice in prepared["store_choices"]}
    assert {kind: {run["step"] for run in choice["runs"]} for kind, choice in choices.items()} == {
        "set_entry": {"train", "kick-check"}, "selected_readers": {"kick-check"},
    }
    edited = _post("readTrialAuthoring", "kick-check", campaign, change=change, store_choice=choices[store]["id"])
    client, revision, *_rest, entries = campaign
    response = client.patch("/api/projects/hold-campaign", json={
        "revision": revision, "files": edited["files"], "created": edited["created"],
    })
    assert response.status_code == 200, response.text
    project = client.app.state.project_folders.read("hold-campaign").project
    source = project.steps["kick-check"].set_fields["kick-bank"].axis.set
    changed = compose_document(project.documents.get, source).payload
    expected = deepcopy(entries)
    expected["pulse"]["task_variables"]["kick"]["value"] = "0.7 * sign * axis"
    assert changed["entries"] == expected
    train_source = project.steps["train"].set_fields["kicks"].axis.set
    train = compose_document(project.documents.get, train_source).payload
    assert train["entries"] == (expected if store == "set_entry" else entries)


def _campaign_with_listed_bank():
    files = hold_campaign_files()
    documents = {file["id"]: file["document"] for file in files if file["kind"] == "document"}
    steps = {file["id"]: file["step"] for file in files if file["kind"] == "step"}
    steps["kick-check"]["set_fields"] = {
        "kick-bank": {"axis": {"set": "command-kicks"}, "sampling": {"kind": "listed"}},
    }
    return documents, steps


def _compile_campaign(documents, steps, *, readers=BaseReaders()):
    bundle = application_registries()
    return compile_project(Project.model_validate({"documents": documents, "steps": steps}), bundle, readers=readers)


def _campaign_request(plan, step):
    (run,) = (run for run in plan.runs if run.key.step == step)
    return decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec


@pytest.mark.parametrize("continued", [None, "inherits", "removes"], ids=[
    "direct", "through-train-checkpoint", "through-checkpoint-without-the-set",
])
def test_evaluate_applies_its_own_trial_set_over_a_placing_train(continued):
    documents, steps = _campaign_with_listed_bank()
    if continued:
        file = successor_file()
        steps[file["id"]] = file["step"]
        if continued == "removes":
            file["step"]["set_fields"] = {"kicks": None}
        steps["kick-check"]["inputs"]["subject"]["step"] = file["id"]

    plan = _compile_campaign(documents, steps)
    assert not plan.diagnostics, plan.diagnostics
    assert not any(row.problems for row in plan.rows), [(row.key, row.problems) for row in plan.rows]
    assert {run.key.step for run in plan.runs} == set(steps)
    trained = _campaign_request(plan, "train").trial_documents
    product = trained.product_documents()
    assert set(trained.input_bindings) == set(product.input_bindings)
    assert "kicks" in {variable.id for variable in trained.task.variables}
    assert "kicks" not in {variable.id for variable in product.task.variables}
    assert trained.model != product.model
    if continued:
        successor = _campaign_request(plan, "successor").trial_documents
        expected = trained if continued == "inherits" else product
        assert successor.model == expected.model
        assert successor.task == expected.task
        assert (successor.unplaced is None) == (continued == "removes")

    evaluated = _campaign_request(plan, "kick-check")
    assert evaluated.params["trial_set"] == {"kind": "every_condition"}
    (check,) = (run for run in plan.runs if run.key.step == "kick-check")
    trials = check.evaluation_trials
    base_ids = product.task.condition_ids
    assert {trial.partition("--")[0] for trial in trials} == set(base_ids)
    assert len(trials) > len(base_ids)
    assert all(trial.partition("--")[2].startswith("kick-bank=") for trial in trials)


def test_stored_placing_train_supplies_the_same_evaluate_variation_and_trials():
    documents, steps = _campaign_with_listed_bank()
    planned = _compile_campaign(documents, steps)
    assert not planned.diagnostics, planned.diagnostics
    (train,) = (run for run in planned.runs if run.key.step == "train")
    digest = "a" * 64
    subject = TerminalTrainSubject(
        receipt=ContentObjectRef((digest, 1)),
        model=Product(name="model", content=ContentRef(
            sha256=digest, size=1, media_type=MODEL_TREE_MEDIA_TYPE, tree=True,
        )),
    )
    stored_source = TerminalTrainSource(train.request_id, subject, _campaign_request(planned, "train"))
    check = steps["kick-check"]
    check["inputs"]["subject"] = {"run": train.request_id}
    stored = _compile_campaign(
        documents, {"kick-check": check},
        readers=BaseReaders(terminal_train={train.request_id: stored_source}.get),
    )
    assert not stored.diagnostics, stored.diagnostics
    (run,) = stored.runs
    assert not run.problems, run.problems
    assert run.inputs["subject"].terminal == subject
    request = _campaign_request(stored, "kick-check")
    assert request.params["trial_set"] == {"kind": "every_condition"}
    assert request == _campaign_request(planned, "kick-check")
    (same_project_check,) = (run for run in planned.runs if run.key.step == "kick-check")
    assert run.evaluation_trials == same_project_check.evaluation_trials


def test_evaluate_reads_each_placing_train_sweep_models_mass(monkeypatch):
    from feedbax.training import evaluation_variant

    documents, steps = _campaign_with_listed_bank()
    mass = ModelAddress.at_stored_path(("interior", "components", "plant", "fields", "mass"))
    steps["train"]["sweep"] = {"axes": {"mass": {
        "path": model_field_path(mass), "range": {"start": 3, "stop": 5, "count": 2},
    }}}
    steps["kick-check"]["sweep"] = {"axes": {"model": {"input": "subject"}}}
    graph_masses = []
    resolve = evaluation_variant.resolve_evaluation_variant

    def observe(graph, *args, **kwargs):
        (plant,) = (node for path, node in graph_leaf_specs(graph) if path[-1] == "plant")
        graph_masses.append(plant.params["mass"])
        return resolve(graph, *args, **kwargs)

    monkeypatch.setattr(evaluation_variant, "resolve_evaluation_variant", observe)
    plan = _compile_campaign(documents, steps)
    assert not plan.diagnostics, plan.diagnostics
    assert not any(row.problems for row in plan.rows), [(row.key, row.problems) for row in plan.rows]
    assert [run.key.step for run in plan.runs].count("kick-check") == 2
    assert set(graph_masses) == {3, 5}


def test_plan_places_a_checkpoint_projection_refusal_on_the_set_fields(monkeypatch):
    """Caught: placing a Set changes a component of the published Model that no entry names, and the change is dropped
    instead of refused."""
    from feedbax._recent import Recent
    from feedbax.compiler import set_fields

    documents, steps = _campaign_with_listed_bank()
    lower = set_fields.lower_trial_sets

    def change_common_owner(*args, **kwargs):
        model, task, origins = lower(*args, **kwargs)
        components = model.interior.components
        plant = components["plant"]
        changed = plant.model_copy(update={"fields": plant.fields | {"mass": 8}})
        interior = model.interior.model_copy(update={"components": components | {"plant": changed}})
        return model.model_copy(update={"interior": interior}), task, origins

    monkeypatch.setattr(set_fields, "lower_trial_sets", change_common_owner)
    monkeypatch.setattr(set_fields, "PLACED", Recent(8))  # Neither an earlier placement nor the planted one is shared.
    plan = _compile_campaign(documents, steps)
    (train,) = (row for row in plan.rows if row.key.step == "train")
    (problem,) = train.problems
    assert problem.path == "/set_fields"
    assert problem.detail == "The trial Set changes an owner that is also in the published Model."
    assert problem.model_address == ModelAddress.at_stored_path(("interior", "components", "plant"))
