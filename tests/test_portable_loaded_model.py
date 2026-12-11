"""A copied project carries its pinned Model and retains exact executable archive weights."""

from base64 import b64decode
from copy import deepcopy
from io import BytesIO
import json
from shutil import copytree, ignore_patterns, rmtree
from zipfile import ZipFile

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from feedbax.compiler.model_document import complete_model_fields
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.loaded_model import encode_imported_model_document
from feedbax.contracts.project import LoadedModelDocument, Project
from feedbax.contracts.request_identity import decode_request
from feedbax.host.model_archive import export_model_archive
from feedbax.host.model_checkpoint import SemanticModelWriter
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import read_active_roots
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.model_tree import MODEL_CHECKPOINT_STORE
from feedbax.web.app import create_app
from tests.support.host import job_row, token, wait_until
from tests.support.saved_project import save_project
from tests.support.portable_loaded_model import check_plan, expect, load, _loaded, seed

pytest_plugins = ["tests.support.model_archive"]


def _clone(projects, name):
    return copytree(projects / "original", projects / name, ignore=ignore_patterns("results", ".studio-write.lock"))


def _root_id(loaded):
    source = loaded.lower()
    return f"loaded-model-import:{source.model.sha256}:{source.weights.descriptor.sha256}"


def _different_archive(transaction, archive, graph, components):
    with ZipFile(BytesIO(archive)) as zip_file:
        spec = GraphSpec.model_validate_json(zip_file.read("graph.json"))
    writer = SemanticModelWriter.for_graph(spec, None, components)
    assert writer is not None
    checkpoint = writer.publish(transaction, (graph,), templates=(graph,), replica_ids=("a",))
    changed = export_model_archive(
        ImmutableArtifactBlobProvider(transaction / MODEL_CHECKPOINT_STORE), checkpoint.tree, checkpoint.encoding,
    )
    assert isinstance(changed, bytes) and changed != archive
    return changed


def test_loaded_evaluate_model_view_uses_current_authored_labels(tmp_path):
    from web.e2e.studio.fixtures.canonical_train import (
        HOLD_CAMPAIGN_LOADED, hold_campaign_archive, hold_campaign_files, loaded_check_file,
    )

    authored = {"documents": {}, "steps": {}}
    for file in (*hold_campaign_files(), loaded_check_file()):
        kind = file["kind"]
        authored[kind + "s"][file["id"]] = file[kind]
    model_key = authored["documents"]["heavy-point-mass"]["base"]["document"]
    project = "hold-campaign"
    path = f"/api/projects/{project}"
    run = {"variant": "default", "step": "loaded-check", "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        save_project(folders.root / project, Project.model_validate(authored))
        imported = expect(load(
            client, project, b64decode(hold_campaign_archive()), name=HOLD_CAMPAIGN_LOADED, model=model_key,
        ), 201)
        loaded = _loaded(imported, name=HOLD_CAMPAIGN_LOADED)
        before = folders.read_plan(project, revision=imported["members"]["revision"]).plan
        (request_id,) = [row.request_id for row in before.runs if row.key.step == run["step"]]
        pin = tmp_path / project / "models" / f"{loaded.model_revision.sha256}.model.json"
        pinned = pin.read_bytes()

        revised = folders.read(project).project.model_copy(deep=True)
        model = revised.documents[model_key].payload
        model["ports"]["inputs"]["target_pos"]["label"] = "Desired position"
        model["ports"]["outputs"]["command"]["label"] = "Motor output"
        model["interior"]["components"]["cell"]["label"] = "Feedback controller"
        wires = model["interior"]["wires"]
        wires["sensed-target"] = wires.pop("target")
        save_project(folders.root / project, revised)
        revision = expect(client.get(path))["revision"]
        after = folders.read_plan(project, revision=revision).plan
        assert [row.request_id for row in after.runs if row.key.step == run["step"]] == [request_id]
        assert pin.read_bytes() == pinned

        view = expect(client.post(f"{path}/model/projection", json={
            "revision": revision, "run": run, "document": model_key,
        }))["resolved_model"]
        assert {key: item["label"] for key, item in view["interior"]["components"].items()} == {
            "plant": "Point mass", "cell": "Feedback controller", "readout": "Motor command",
        }
        wire = view["interior"]["wires"]["target"]
        assert view["ports"]["inputs"][wire["source"]["port"]]["label"] == "Desired position"
        assert view["interior"]["components"][wire["target"]["component"]]["label"] == "Feedback controller"

        task_view = expect(client.post(f"{path}/authoring/trials", json={"revision": revision, "run": run}))
        assert {port["id"]: port["name"] for port in task_view["inputs"]} == {"target_pos": "Desired position"}
        assert any(
            output["address"]["element"].get("end") == {"owner": "outputs", "port": "command"}
            and output["value"]["name"] == "Motor output" for output in task_view["outputs"]
        )

        del wires["sensed-target"]
        save_project(folders.root / project, revised)
        revision = expect(client.get(path))["revision"]
        view = expect(client.post(f"{path}/model/evaluate-model", json={
            "revision": revision, "run": run, "scope": {"kind": "step"},
        }))
        assert view["resolved_model"] is None
        (problem,) = view["problems"]
        assert problem["code"] == "invalid_document"
        assert "no matching wire" in problem["detail"]


def test_copied_project_runs_loaded_evaluate_and_train_from_exact_portable_assets(inline_host, tmp_path, monkeypatch, native_archive):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    model, components, _, _, archive, checkpoint = native_archive
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        seed(folders, "original")
        loaded = _loaded(expect(load(client, "original", archive), 201))
        source = loaded.lower()
        assert loaded.archive is None
        assert source.weights == checkpoint.tree and source.encoding == checkpoint.encoding
        asset = loaded.archive_path("portable")
        projection = f"models/{source.model.sha256}.model.json"
        original = tmp_path / "original"
        assert (original / asset).read_bytes() == archive
        authored = (original / "documents/portable.json").read_bytes()
        assert len(authored) <= 600
        assert set(json.loads(authored)["payload"]) == {"model", "model_revision", "weights", "encoding_sha256"}
        for pin in (source.model.sha256, source.weights.descriptor.sha256, source.encoding.descriptor_sha256):
            assert authored.count(pin.encode()) == 1
        assert (original / projection).read_bytes() == encode_imported_model_document(complete_model_fields(model.with_keyed_root_ports(), components))
        warm = check_plan(folders, "original")

        cold = _clone(tmp_path, "clone")
        rmtree(original)
        assert not (cold / "results").exists()
        rebuilt = check_plan(folders, "clone")
        assert warm.plan.requests == rebuilt.plan.requests and warm.plan.documents == rebuilt.plan.documents
        store = ImmutableArtifactBlobProvider(rebuilt.store_path)
        assert store.get_object(loaded.lower().model) == (cold / projection).read_bytes()
        assert export_model_archive(store, source.weights, source.encoding) == archive
        assert len(read_active_roots(store, (_root_id(loaded),))) == 1

        decoded = {row.key.step: decode_request(rebuilt.plan.requests[row.request_id], rebuilt.plan.documents.__getitem__)
                   for row in rebuilt.plan.runs}
        assert decoded["evaluate"].inputs["subject"] == decoded["train"].inputs["checkpoint"]
        started = expect(client.post("/api/projects/clone/train-runs", json={
            "revision": rebuilt.revision,
            "token": token("portable-fresh-clone"),
            "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in ("evaluate", "train")],
        }), 202)["items"]
        assert [item["disposition"] for item in started] == ["admitted", "admitted"]
        for item in started:
            def complete():
                job = job_row(inline_host, item["job_id"])
                return job if job is not None and job["outcome"] is not None else None

            job = wait_until(complete)
            assert job["state"] == "succeeded", job["outcome"]
            outcome = ContentObjectRef.model_validate(job["outcome"]["store_success"])
            receipt = SuccessView(store).read_success(outcome).receipt
            assert receipt.request.id in rebuilt.plan.requests
        (cold / asset).unlink()
        (cold / projection).unlink()
        assert check_plan(folders, "clone").plan.requests == warm.plan.requests


def test_same_name_load_reuses_pins_and_repairs_missing_assets_at_the_checked_revision(tmp_path, native_archive):
    model, components, first, _, archive, _ = native_archive
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        seed(folders, "original")
        imported = expect(load(client, "original", archive), 201)
        loaded = _loaded(imported)
        revision = imported["members"]["revision"]

        def stored():
            return LoadedModelDocument.model_validate(folders.read("original").project.documents["portable"].payload)
        again = expect(load(client, "original", archive, revision=revision), 201)
        assert (again["document"], again["members"]["revision"], again["members"]["documents"]) == ("portable", revision, {})
        other = _loaded(expect(load(client, "original", archive, name="equal"), 201), "equal")
        assert other.lower() == loaded.lower()
        assert other.archive is None and other.archive_path("equal") != loaded.archive_path("portable")
        root = tmp_path / "original"
        assert len(list((root / "models").glob("*.model.json"))) == 1
        assert load(client, "original", archive, revision=revision).status_code == 409
        current = expect(client.get("/api/projects/original"))["revision"]
        projection = next((root / "models").glob("*.model.json"))
        projection.unlink()
        rmtree(root / "results")
        expect(load(client, "original", archive, revision=current), 201)
        assert stored() == loaded and projection.read_bytes() == encode_imported_model_document(complete_model_fields(model.with_keyed_root_ports(), components))

        authored = deepcopy(folders.read("original").project)
        authored.documents["point-mass"].payload["step_seconds"] = "0.02 s"
        save_project(folders.root / "original", authored)
        latest = expect(client.get("/api/projects/original"))["revision"]
        store = ImmutableArtifactBlobProvider(root / "results")
        changed = _different_archive(tmp_path / "other", archive, first, components)
        assert load(client, "original", changed, revision=latest).status_code == 422

        asset = root / loaded.archive_path("portable")
        asset.write_bytes(b"different user bytes")
        assert load(client, "original", archive, revision=latest).status_code == 422
        assert asset.read_bytes() == b"different user bytes"
        asset.unlink()
        rmtree(store.root)
        repaired = expect(load(client, "original", archive, revision=latest), 201)
        assert repaired["members"]["revision"] == latest
        assert stored() == loaded and asset.read_bytes() == archive
        assert store.get_object(loaded.lower().model) == encode_imported_model_document(complete_model_fields(model.with_keyed_root_ports(), components))
        assert len(read_active_roots(store, (_root_id(loaded),))) == 1


def test_cold_plan_checks_assets_before_publishing_any_store_bytes(tmp_path, native_archive):
    _, components, first, _, archive, _ = native_archive
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        seed(folders, "original")
        loaded = _loaded(expect(load(client, "original", archive), 201))
        warm = check_plan(folders, "original")
        asset = loaded.archive_path("portable")
        projection = f"models/{loaded.model_revision.sha256}.model.json"
        with pytest.raises(ValidationError):
            LoadedModelDocument.model_validate(loaded.model_dump(mode="json") | {"archive": "models/../portable.feedbax-model"})

        def refused(name, phrase):
            plan = folders.read_plan(name, revision=None).plan
            assert not plan.runs
            assert {item.path for item in plan.diagnostics} == {"inputs.subject", "inputs.checkpoint"}
            assert all(phrase in item.detail for item in plan.diagnostics), plan.diagnostics
            assert not (tmp_path / name / "results").exists()

        swapped = _clone(tmp_path, "swapped")
        (swapped / asset).write_bytes(_different_archive(tmp_path / "other", archive, first, components))
        refused("swapped", "pinned weights or encoding")
        (swapped / asset).write_bytes(archive)
        assert check_plan(folders, "swapped").plan.requests == warm.plan.requests

        edited = _clone(tmp_path, "edited")
        (edited / projection).write_bytes(b"{}")
        refused("edited", "pinned Model revision")

        linked = _clone(tmp_path, "linked")
        (linked / asset).unlink()
        (linked / asset).symlink_to(tmp_path / "original" / asset)
        refused("linked", "symlink")

        linked_dir = _clone(tmp_path, "linked-dir")
        rmtree(linked_dir / "models")
        (linked_dir / "models").symlink_to(tmp_path / "original" / "models", target_is_directory=True)
        refused("linked-dir", "symlink")


def test_loaded_model_locator_and_request_identity_survive_a_respelling(tmp_path, native_archive):
    _, _, _, _, archive, _ = native_archive
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        folders = client.app.state.project_folders
        seed(folders, "original")
        imported = expect(load(client, "original", archive), 201)
        loaded = _loaded(imported)
        asset = loaded.archive_path("portable")
        requests = check_plan(folders, "original").plan.requests

        respelled = _clone(tmp_path, "respelled")
        file = respelled / "documents/portable.json"
        document = json.loads(file.read_bytes())
        document["payload"]["archive"] = asset
        document["payload"]["model"]["pointer"] = None
        file.write_text(json.dumps(document, sort_keys=True))
        task_file = respelled / "documents/simple-reaches-task.json"
        task = json.loads(task_file.read_bytes())
        task["payload"]["epochs"]["move"]["end"]["length"] = "80 ms"
        task_file.write_text(json.dumps(task))
        assert check_plan(folders, "respelled").plan.requests == requests

        missing = _clone(tmp_path, "missing-projection")
        (missing / f"models/{loaded.model_revision.sha256}.model.json").unlink()
        failed = folders.read_plan("missing-projection", revision=None).plan
        assert not failed.runs and all("needs its project assets" in item.detail for item in failed.diagnostics)
        assert not (missing / "results").exists()


def test_a_retention_report_reads_a_loaded_train_from_project_assets_and_publishes_nothing(tmp_path, native_archive):
    """Caught: the report compiles the Train with a reader of the Store alone, so a Loaded Model whose bytes are only in
    `models/` makes its Train's roots unavailable; or the report publishes those bytes into the Store."""
    from hashlib import sha256

    from feedbax.persistence.artifact_custody import content_object_relative_path
    from feedbax.host import HostClient
    from tests.support.commands import command

    archive = native_archive[4]
    host = HostClient(tmp_path / ".absent-host", interpreter=None)
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off", host=host)) as client:
        folders = client.app.state.project_folders
        seed(folders, "original")
        source = _loaded(expect(load(client, "original", archive), 201)).lower()
        store = ImmutableArtifactBlobProvider(tmp_path / "original" / "results")
        absent = [source.model, source.weights.descriptor, *(member.object for member in store.get_tree(source.weights).files)]
        for ref in absent:
            (store.root / content_object_relative_path(ref.sha256)).unlink()

        def files():
            return {
                path.relative_to(store.root).as_posix(): sha256(path.read_bytes()).hexdigest()
                for path in store.root.rglob("*") if path.is_file()
            }

        before = files()
        code, out, err = command(client.app.state, "store", "gc", "--dry-run", "original", cwd=tmp_path)
        after = files()
    # The compile's read of the absent model records it as damage, as any Plan of the revision does.
    damage = f"integrity/{source.model.sha256[:2]}/{source.model.sha256}"
    assert {name for name in after.keys() | before.keys() if after.get(name) != before.get(name)} == {damage, "journal"}
    assert code == 2 and out, err
    gaps = json.loads(out)["objects"]["gaps"]
    digests = {ref.sha256 for ref in absent}
    unexplained = [
        gap for gap in gaps
        if not gap.startswith("Host job roots unavailable") and "no complete Store-root traversal for evaluate" not in gap
        and not any(digest in gap for digest in digests)
    ]
    assert not unexplained, gaps
