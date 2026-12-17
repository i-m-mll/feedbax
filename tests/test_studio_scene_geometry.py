"""The project route serves Model-addressed geometry for one revision."""

from types import SimpleNamespace

from fastapi.testclient import TestClient
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.builtins.mechanics.direct_force_components import TwoLinkArm
from feedbax.compiler.model_document import lower_planar_scene_interior
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import load_text_project
from feedbax.mechanics.authored_model import compile_planar_model
from feedbax.runtime.graph import init_state_from_component
from feedbax.studio import scene_geometry
from feedbax.web.app import create_app
from tests.fixtures.scene_geometry import scene_files, seed_scene_project
from tests.support.saved_project import save_project
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.application_registry import installed_component_registry


_PROJECT = "/api/projects/scene"
_SCENE = f"{_PROJECT}/op/readSceneGeometry"


@pytest.fixture
def project(tmp_path):
    pytest.importorskip("mujoco")
    root = tmp_path / "scene"
    seed_scene_project(root)
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        yield root, client


def _source(client, document):
    snapshot = client.post(_PROJECT + "/op/readProject", json={})
    assert snapshot.is_success, snapshot.text
    return {
        "revision": snapshot.json()["revision"],
        "document_id": document,
        "draw": {"kind": "rest"},
    }


def _read(client, source):
    response = client.post(_SCENE, json=source)
    assert response.is_success, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def _edit(client, document, component, path, value):
    snapshot = client.post(_PROJECT + "/op/readProject", json={}).json()
    response = client.post(f"{_PROJECT}/op/editModel", json={
        "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
        "document": document,
        "command": {"operation": {
            "op": "set_field", "value": value,
            "address": {"composites": ["mechanics"], "element": {
                "kind": "field", "parent": {"kind": "component", "id": component}, "path": ["fields", *path],
            }},
        }},
    })
    assert response.is_success, response.text
    assert response.json()["result"]["status"] == "applied", response.text


def _recorded_fixture(client, monkeypatch, *addresses):
    result = SimpleNamespace(recorded_pose_addresses=lambda _: frozenset(addresses))
    monkeypatch.setattr(client.app.state.job_service, "read_evaluation_result", lambda **_: result)


def test_scene_batches_native_poses_at_one_revision(project, monkeypatch):
    import mujoco

    root, client = project
    saved = load_text_project(root)
    model = StoredModelDocument.model_validate(saved.project.documents["chain"].payload).lower()
    topology = lower_planar_scene_interior(model, ("mechanics",), installed_component_registry())
    compiled = compile_planar_model(topology)
    data = mujoco.MjData(compiled.model)
    effector = compiled.site_ids[compiled.effector_site]
    joint_coordinates = ([0.43, -0.67, 0.26], compiled.model.qpos0.tolist(), [-0.31, 0.58, -0.48])
    tips = []
    for qpos in joint_coordinates:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(compiled.model, data)
        tips.append(data.site_xpos[effector, :2].tolist())

    compile_count = 0

    def count_compiles(graph):
        nonlocal compile_count
        compile_count += 1
        return compile_planar_model(graph)

    monkeypatch.setattr(scene_geometry, "compile_planar_model", count_compiles)
    source = _source(client, "chain")
    configuration = ModelAddress.at_state((), "mechanics", "skeleton/qpos").to_text()
    _recorded_fixture(client, monkeypatch, configuration)
    request = {**source, "draw": {
        "kind": "recorded", "result": "trial", "poses": [{configuration: coordinates} for coordinates in joint_coordinates],
    }}
    drawn = _read(client, request)["drawn"]
    assert compile_count == 1
    assert len(drawn["frames"]) == 3
    (element,) = drawn["elements"]
    assert "diagnostic" not in element
    for frame, expected in zip(drawn["frames"], tips, strict=True):
        mechanism, = frame["geometry"].values()
        assert mechanism["links"][-1]["end"] == pytest.approx(expected)
        assert [link["joint"]["element"]["id"] for link in mechanism["links"]] == [
            "shoulder", "elbow", "wrist",
        ]

    malformed = request | {"draw": request["draw"] | {"poses": [{configuration: [0.1]}]}}
    rejected_geometry = _read(client, malformed)["drawn"]
    assert rejected_geometry["frames"][0]["geometry"] == {}
    cause = rejected_geometry["elements"][0]["diagnostic"]["cause"]
    assert cause["kind"] == "message" and "3 finite joint coordinates" in cause["message"]

    _edit(client, "chain", "forearm", ["length"], 0.37)
    _edit(client, "chain", "cross_chain", ["path_points", 1, "offset"], [0.05, -0.07])
    assert client.post(_SCENE, json=request).status_code == 409
    updated = _read(client, _source(client, "chain"))["drawn"]["frame"]
    mechanism, = updated["geometry"].values()
    link = mechanism["links"][1]
    assert np.linalg.norm(np.subtract(link["end"], link["start"])) == pytest.approx(0.37)
    muscle, = mechanism["muscles"]
    assert np.linalg.norm(np.subtract(muscle["points"][1], link["end"])) == pytest.approx(
        np.hypot(0.05, -0.07),
    )


def test_scene_reports_missing_frames(project):
    _, client = project
    _edit(client, "chain", "cross_chain", ["path_points", 1, "frame"], "missing.distal")
    invalid = _read(client, _source(client, "chain"))["drawn"]
    assert invalid["kind"] == "rest" and invalid["frame"]["geometry"] == {}
    (mechanism,) = invalid["elements"]
    cause = mechanism["diagnostic"]["cause"]
    assert mechanism["diagnostic"]["kind"] == "geometry_cannot_be_built"
    assert cause == {"kind": "model_problem", "address": {"composites": ["mechanics"], "element": {"kind": "graph"}}}


def test_a_trial_whose_reset_cannot_be_built_shows_the_model_at_rest_and_why(tmp_path):
    pytest.importorskip("mujoco")
    raw = document_project(authored_documents())
    raw["documents"]["chain"] = next(file["document"] for file in scene_files() if file["id"] == "chain")
    documents = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    documents["model"] = {"document": "chain"}
    del documents["input_bindings"]
    raw["documents"]["task"]["payload"]["links"] = {}
    save_project(tmp_path / "scene", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        rest = _source(client, "chain")
        planned = rest | {"draw": {
            "kind": "planned", "run": {"variant": "default", "step": "train", "row": "default"},
            "trial": "nominal", "selection": "nominal",
        }}
        drawn = _read(client, planned)["drawn"]
        at_rest = _read(client, rest)["drawn"]
    cause = drawn.pop("cause")
    assert drawn == at_rest | {"kind": "unposed"}
    assert drawn["frame"]["geometry"]
    assert cause == {
        "kind": "model_problem", "address": {"composites": ["mechanics"], "element": {"kind": "wire", "id": "effector"}},
    }


def test_project_geometry_matches_the_recorded_arm_tip_and_poses_every_mechanism(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    files = scene_files()
    components = files[0]["document"]["payload"]["interior"]["components"]
    components["mechanics"]["interior"]["components"]["upper"]["label"] = "Upper arm"
    components["plants"] = {
        "kind": "composite", "label": "Plants", "ports": {},
        "interior": {
            "components": {
                "arm": {
                    "kind": "leaf", "label": "Arm", "type": "feedbax.TwoLinkArm",
                    "fields": {"link_lengths": [0.4, 0.5]},
                },
                "mass": {"kind": "leaf", "label": "Mass", "type": "feedbax.PointMass"},
            },
        },
    }
    seed_scene_project(tmp_path / "scene", files)

    arm = TwoLinkArm(link_lengths=[0.4, 0.5])
    state = init_state_from_component(arm)
    state = arm.replace_state_value(state, ("effector", "pos"), jnp.array([0.3, 0.2]))
    outputs, state = arm({"force": jnp.array([1.0, -1.0])}, state, key=jax.random.PRNGKey(0))
    recorded = arm.state_view(state)
    angles = recorded.plant.skeleton.angle.tolist()
    effector = outputs["effector"].pos.tolist()
    arm_angles = ModelAddress.at_state(("plants",), "arm", "skeleton/angle").to_text()
    arm_position = ModelAddress.at_state(("plants",), "arm", "effector/position").to_text()
    mass_position = ModelAddress.at_state(("plants",), "mass", "effector/position").to_text()
    mass_skeleton = ModelAddress.at_state(("plants",), "mass", "skeleton/position").to_text()

    with TestClient(create_app(projects_dir=tmp_path)) as client:
        _recorded_fixture(client, monkeypatch, arm_angles, arm_position, mass_position, mass_skeleton)
        source = {"revision": client.post(_PROJECT + "/op/readProject", json={}).json()["revision"], "document_id": "single"}
        route = f"{_PROJECT}/op/readSceneGeometry"
        response = client.post(route, json={
            **source, "draw": {"kind": "recorded", "result": "trial", "poses": [{
                arm_angles: angles, mass_position: [0.2, -0.1],
            }]},
        })
        assert response.is_success, response.text
        assert response.headers["Cache-Control"] == "no-store"
        result = response.json()["drawn"]
        (frame,) = result["frames"]
        elements = {item["address"]["element"]["id"]: item for item in result["elements"]}
        geometries = {
            name: frame["geometry"][key] for name, item in elements.items()
            if (key := ModelAddress.model_validate(item["address"]).to_text()) in frame["geometry"]
        }
        assert geometries.keys() == {"arm", "mass"}
        assert "skeleton qpos was not retained" in elements["mechanics"]["diagnostic"]["message"]
        assert geometries["arm"]["links"][-1]["end"] == pytest.approx(effector)
        assert geometries["arm"]["links"][-1]["joint"]["element"]["path"] == ["geometry", "joint", 1]
        assert elements["mass"]["name"] == "Mass"
        assert geometries["mass"]["position"] == pytest.approx([0.2, -0.1])
        assert geometries["mass"]["point"]["element"]["path"] == ["geometry", "point"]
        preview = _read(client, source | {"draw": {"kind": "rest"}})["drawn"]
        address = ModelAddress.model_validate(elements["mechanics"]["address"]).to_text()
        link = preview["frame"]["geometry"][address]["links"][0]
        assert link["body"]["composites"] == ["mechanics"] and link["body_name"] == "Upper arm"

        preview = client.post(route, json={
            **source, "draw": {"kind": "recorded", "result": "trial", "poses": [{
                arm_position: [0.3, 0.2], mass_skeleton: 0.25,
            }]},
        })
        assert preview.is_success, preview.text
        sampled = preview.json()["drawn"]
        arm, = (item for item in sampled["elements"] if item["name"] == "Arm")
        assert arm["address"]["composites"] == ["plants"]
        assert "skeleton angle was not retained" in arm["diagnostic"]["message"]
        mass = ModelAddress.model_validate(elements["mass"]["address"]).to_text()
        assert sampled["frames"][0]["geometry"][mass]["position"] == pytest.approx([0.25, 0.25])
