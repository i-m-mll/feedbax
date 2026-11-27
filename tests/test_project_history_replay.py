"""Guarded replay of exact authored project snapshots."""

from base64 import b64decode, b64encode
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from feedbax import project_folder
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.jobs import StudioJobEventHistory
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project_io import STUDIO_PATCH_JOURNAL_FILENAME, load_text_project
from feedbax.contracts.studio_project import StudioProjectReplay
from feedbax.host import HostError
from feedbax.persistence.reachability import DEFAULT_SUPERSEDED_DAYS
from feedbax.web.api import jobs
from feedbax.web.app import create_app


URL = "/api/projects/study"
REPLAY = f"{URL}/history/replay"
MODEL = ("document", "model")
DECLARATION = ("declaration", "declaration")
STEP = ("step", "fit")
VARIANTS = [("variant", name) for name in ("10", "2")]
DECLARATION_FILE = "study.feedbax"
MANIFEST = {"schema_version": "feedbax.project.v1", "store": "results"}


def _write(root, relative, value, *, encoding="utf-8"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False) + "\n\n").encode(encoding)
    path.write_bytes(data)
    return data


def _model(period):
    return {
        "label": "Document",
        "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID,
        "payload": {"step_seconds": period, "ports": {}, "interior": {}},
    }


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "study"
    _write(root, DECLARATION_FILE, MANIFEST)
    _write(root, "documents/model.json", _model("10 ms"))
    _write(root, "documents/notes.json", _model("20 ms") | {"label": "Café"})
    _write(root, "presentation.json", {})
    return root, TestClient(create_app(projects_dir=tmp_path))


def _snapshot(client):
    response = client.get(URL)
    assert response.status_code == 200, response.text
    return response.json()


def _files(snapshot):
    return {
        DECLARATION: {"address": {"kind": "declaration", "id": "declaration"},
                      "revision": snapshot["declaration"]["revision"]},
        **{(file["address"]["kind"], file["address"]["id"]): file for file in snapshot["file_revisions"]},
    }


def _read_file_bytes(client, url, *files):
    response = client.post(f"{url}/files/read", json={"files": files})
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()["files"]


def _replay_body(client, current, desired, *addresses, url=URL):
    current_files, desired_files = _files(current), _files(desired)
    requested = [desired_files[key] for key in addresses if key in desired_files]
    revisions = _read_file_bytes(client, url, *requested) if requested else []
    targets = {(file["address"]["kind"], file["address"]["id"]): file["data"] for file in revisions}
    return {
        "revision": current["revision"],
        "files": [
            {
                "address": {"kind": kind, "id": name},
                "before": current_files.get((kind, name), {}).get("revision"),
                "after": targets.get((kind, name)),
            }
            for kind, name in addresses
        ],
    }


def _replay(client, current, desired, *addresses):
    response = client.post(REPLAY, json=_replay_body(client, current, desired, *addresses))
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def test_unedited_file_whitespace_does_not_inflate_open_or_commit(study):
    root, client = study
    original = _write(root, "steps/fit.json", {"label": "Fit", "kind": "train", "base": {"inline": {}}})
    notes = root / "documents/notes.json"
    sizes = []
    for padding in (b"", b" " * 100_000):
        notes.write_bytes(notes.read_bytes().rstrip() + padding)
        (root / "steps/fit.json").write_bytes(original)
        opened = client.get(f"{URL}/open")
        assert opened.status_code == 200, opened.text
        snapshot = opened.json()["snapshot"]
        saved = client.patch(URL, json={
            "revision": snapshot["revision"], "address": {"kind": "step", "id": "fit"},
            "patches": [{"op": "replace", "path": "/label", "value": "New label"}],
        })
        assert saved.status_code == 200, saved.text
        sizes.append((len(opened.content), len(saved.content)))
        for view in (snapshot, saved.json()):
            assert all(set(file) == {"address", "revision"} for file in view["file_revisions"])
            assert set(view["declaration"]) == {"revision", "authored_revision"}
    assert sizes[0] == sizes[1]


def test_an_outside_burst_keeps_exact_revisions_until_a_service_restart(study):
    root, client = study
    model = root / "documents/model.json"
    original = model.read_bytes()
    before = _snapshot(client)
    for save in range(12):
        model.write_bytes(original + b" " * (save + 1))
        _snapshot(client)

    # This edit has not been seen by the Service. The batch must also read the current files.
    changed = _write(root, "documents/model.json", _model("20 ms"), encoding="utf-16")
    old = _files(before)[MODEL]
    new = old | {"revision": sha256_bytes(changed)}
    declaration = _files(before)[DECLARATION]
    answer = _read_file_bytes(client, URL, new, declaration, old)
    assert [file["revision"] for file in answer] == [new["revision"], declaration["revision"], old["revision"]]
    assert [b64decode(file["data"]) for file in answer] == [
        changed, (root / DECLARATION_FILE).read_bytes(), original,
    ]

    restarted = TestClient(create_app(projects_dir=root.parent))
    with restarted:
        failed = restarted.post(f"{URL}/files/read", json={"files": [new, old, declaration]})
        assert failed.status_code == 409 and failed.headers["Cache-Control"] == "no-store"
        assert failed.json() == {"detail": {
            "code": "file_revision_unavailable", "addresses": [old["address"]],
        }}
        (current,) = _read_file_bytes(restarted, URL, new)
        assert b64decode(current["data"]) == changed
        wrong_file = new | {"address": {"kind": "document", "id": "notes"}}
        assert restarted.post(f"{URL}/files/read", json={"files": [wrong_file]}).status_code == 409


def test_reading_a_revision_keeps_it_ahead_of_older_reads_under_churn(study, monkeypatch):
    root, _client = study
    template = root / "documents/model.json"
    original = template.read_bytes()
    other_files = sum(len(value) for name, value in load_text_project(root).files.items()
                      if name != "documents/model.json")
    monkeypatch.setattr(project_folder, "_AUTHORED_FILE_CACHE_BYTES", other_files + 2 * (len(original) + 100))
    client = TestClient(create_app(projects_dir=root.parent))

    def write_revision(period):
        template.write_bytes(original.replace(b"10 ms", period) + b" " * 100)
        return _files(_snapshot(client))[MODEL]

    first = write_revision(b"11 ms")
    second = write_revision(b"12 ms")
    _read_file_bytes(client, URL, first)
    latest = write_revision(b"13 ms")
    first_bytes, current_bytes = _read_file_bytes(client, URL, first, latest)
    assert b"11 ms" in b64decode(first_bytes["data"])
    assert b"13 ms" in b64decode(current_bytes["data"])
    failed = client.post(f"{URL}/files/read", json={"files": [second]})
    assert failed.status_code == 409, failed.text


def test_snapshot_reports_retention_default_separately_from_authored_null(study):
    root, client = study
    before = _snapshot(client)
    assert "keep_superseded" not in before["settings"]
    assert before["default_keep_superseded_days"] == DEFAULT_SUPERSEDED_DAYS

    _write(root, DECLARATION_FILE, MANIFEST | {"settings": {"keep_superseded": None}})
    after = _snapshot(client)
    assert after["settings"]["keep_superseded"] is None
    assert after["default_keep_superseded_days"] == before["default_keep_superseded_days"]


def test_settings_patch_and_inverse_write_the_declaration_without_changing_its_sweep(study):
    root, client = study
    sweep = {"sweep": {}, "variants": ["baseline"]}
    _write(root, "variants/baseline.json", {"label": "Baseline"})
    _write(root, DECLARATION_FILE, MANIFEST | sweep)
    before = _snapshot(client)
    body = {
        "revision": before["revision"],
        "address": dict(zip(("kind", "id"), DECLARATION)),
        "patches": [
            {"op": "add", "path": "/settings/keep_superseded", "value": 7},
            {"op": "add", "path": "/settings/run_only_on_request", "value": ["fit"]},
        ],
    }
    saved = client.patch(URL, json=body)
    assert saved.status_code == 200, saved.text
    settings = {"keep_superseded": 7, "run_only_on_request": ["fit"]}
    assert saved.json()["settings"] == settings
    assert client.get(f"{URL}/open").json()["configuration"]["settings"] == settings
    assert json.loads((root / DECLARATION_FILE).read_bytes()) == MANIFEST | sweep | {"settings": settings}
    assert client.patch(URL, json=body).status_code == 409

    revision = saved.json()["revision"]
    undone = client.patch(URL, json=body | {
        "revision": revision,
        "patches": [{"op": "replace", "path": "/settings", "value": {}}],
    })
    assert undone.status_code == 200, undone.text
    assert undone.json()["settings"] == {}
    assert undone.json()["file_revisions"] == before["file_revisions"]
    assert undone.json()["declaration"]["authored_revision"] == before["declaration"]["authored_revision"]


def test_replay_restores_exact_model_bytes_and_emits_one_revision(study, monkeypatch):
    root, client = study
    path = root / "documents/model.json"
    original = path.read_bytes()
    before = _snapshot(client)
    changed = _write(root, "documents/model.json", _model("20 ms"), encoding="utf-16")
    outside = _snapshot(client)
    (file,) = _read_file_bytes(client, URL, _files(outside)[MODEL])
    assert b64decode(file["data"]) == changed
    patch = client.patch(URL, json={
        "revision": outside["revision"], "address": {"kind": "document", "id": "model"},
        "patches": [{"op": "replace", "path": "/payload/step_seconds", "value": "30 ms"}],
    })
    assert patch.status_code == 422

    monkeypatch.setattr(jobs, "_FOLDER_OBSERVATION_INTERVAL", 0)
    body = _replay_body(client, outside, before, MODEL)

    class JobsStream:
        calls = 0

        def events(self, *, after, projects, wait, machine):
            self.calls += 1
            if self.calls == 2:
                restored = project_folder.ProjectFolder(root.parent).replay(
                    root.name, StudioProjectReplay.model_validate(body),
                )
                assert restored.revision == before["revision"]
            if self.calls > 2:
                raise HostError("unavailable", "Stream ended")
            return 0, StudioJobEventHistory(cursor=0, oldest_cursor=0, events=[])

    client.app.state.job_activity = JobsStream()
    response = client.get("/api/events?folder=study")
    assert response.status_code == 200
    notices = [
        json.loads(frame.split("\ndata: ", 1)[1])
        for frame in response.text.split("\n\n") if frame.startswith("event: project_revision\n")
    ]
    assert [notice["revision"] for notice in notices] == [outside["revision"], before["revision"]]
    assert path.read_bytes() == original
    redo = _replay(client, before, outside, MODEL)
    assert redo == outside
    assert path.read_bytes() == changed


def test_replay_validates_every_target_before_publication(study):
    root, client = study
    before = _snapshot(client)
    body = _replay_body(client, before, before, MODEL, STEP)
    model, step = body["files"]
    original = model["after"]
    step["after"] = b64encode(b'{"kind":"train","label":"Fit","base":{"inline":{}}}').decode()
    invalid_model = _model("10 ms")
    del invalid_model["payload"]["step_seconds"]
    model["after"] = b64encode(json.dumps(invalid_model).encode()).decode()
    assert client.post(REPLAY, json=body).status_code == 422
    step["after"] = b64encode(b'{"kind":"train","base":{"inline":{"x":1e999}}}').decode()
    model["after"] = original
    assert client.post(REPLAY, json=body).status_code == 422
    model["before"] = "0" * 64
    conflict = client.post(REPLAY, json=body)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["current"] == before["revision"]
    model["before"] = _files(before)[MODEL]["revision"]
    body["revision"] = "0" * 64
    assert client.post(REPLAY, json=body).status_code == 409
    body["revision"] = before["revision"]
    for kind, name in (("step", "../fit"), ("presentation", "presentation")):
        step["address"] = {"kind": kind, "id": name}
        assert client.post(REPLAY, json=body).status_code == 422
    assert _snapshot(client) == before
    assert not (root / "steps").exists()
    assert not (root / STUDIO_PATCH_JOURNAL_FILENAME).exists()


def test_replay_recovers_variant_creation_and_removal_and_retains_configuration(study, monkeypatch):
    root, client = study
    before = _snapshot(client)
    step_data = _write(root, "steps/fit.json", {
        "label": "Train",
        "kind": "train", "base": {"inline": {}},
        "sweep": {"axes": {"sample": {"values": {"10": {"value": 10}, "2": {"value": 2}}}}},
    })
    _write(root, "variants/10.json", {"label": "ten"})
    _write(root, "variants/2.json", {"label": "two"})
    _write(root, DECLARATION_FILE, {**MANIFEST, "sweep": {}, "variants": ["10", "2"]})
    outside = _snapshot(client)
    renamed = {**MANIFEST, "store": "other", "settings": {"foo": "bar"}}
    renamed_file = "renamed.feedbax"
    (root / DECLARATION_FILE).rename(root / renamed_file)
    _write(root, renamed_file, {**renamed, "sweep": {}, "variants": ["10", "2"]})
    current = _snapshot(client)
    assert current["declaration"]["authored_revision"] == outside["declaration"]["authored_revision"]
    assert current["declaration"]["revision"] != outside["declaration"]["revision"]
    invalid = client.post(REPLAY, json=_replay_body(client, current, before, VARIANTS[0]))
    assert invalid.status_code == 422

    untouched = {name: (root / name).read_bytes() for name in ("documents/notes.json", "presentation.json")}
    writer = project_folder.write_bytes_atomic
    interrupt = True

    def interrupt_declaration(path, data, **kwargs):
        nonlocal interrupt
        if path.name == renamed_file and interrupt:
            interrupt = False
            raise OSError("interrupted before declaration publication")
        return writer(path, data, **kwargs)

    monkeypatch.setattr(project_folder, "write_bytes_atomic", interrupt_declaration)
    addresses = (STEP, *VARIANTS, DECLARATION)
    journal = root / STUDIO_PATCH_JOURNAL_FILENAME
    response = client.post(REPLAY, json=_replay_body(client, current, before, *addresses))
    assert response.status_code == 503
    assert journal.is_file() and not (root / "variants/10.json").exists()
    (root / renamed_file).rename(root / "outside.feedbax")
    assert client.get(f"{URL}/open").status_code == 422
    assert journal.is_file()
    (root / "outside.feedbax").rename(root / renamed_file)
    removed = _snapshot(client)
    assert not journal.exists()
    assert json.loads((root / renamed_file).read_bytes()) == renamed
    assert removed["declaration"]["authored_revision"] == before["declaration"]["authored_revision"]
    assert not (root / "steps/fit.json").exists()

    (root / "variants").rmdir()
    (root / "steps").rmdir()
    interrupt = True
    response = client.post(REPLAY, json=_replay_body(client, removed, outside, *addresses))
    assert response.status_code == 503
    assert journal.is_file() and (root / "variants/10.json").is_file()
    restored = _snapshot(client)
    assert not journal.exists()
    assert restored["declaration"]["authored_revision"] == outside["declaration"]["authored_revision"]
    assert json.loads((root / renamed_file).read_bytes()) == {
        **renamed, "sweep": {}, "variants": ["10", "2"],
    }
    assert list(load_text_project(root).project.sweep.rows) == ["10", "2"]
    assert (root / "steps/fit.json").read_bytes() == step_data
    assert {name: (root / name).read_bytes() for name in untouched} == untouched


def test_replay_refuses_a_symlinked_family(study, tmp_path: Path):
    root, client = study
    before = _snapshot(client)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "steps").symlink_to(outside, target_is_directory=True)
    body = _replay_body(client, before, before, STEP)
    body["files"][0]["after"] = b64encode(b'{"kind":"train","label":"Fit","base":{"inline":{}}}').decode()
    assert client.post(REPLAY, json=body).status_code == 422
    assert list(outside.iterdir()) == []
    assert not (root / STUDIO_PATCH_JOURNAL_FILENAME).exists()


def test_replay_case_only_rename_is_order_independent(study):
    root, client = study
    original = root / "documents/model.json"
    renamed = original.with_name("Model.json")
    before = _snapshot(client)
    if renamed.exists():
        add_alias = _replay_body(client, before, before, ("document", "Model"))
        (file,) = _read_file_bytes(client, URL, _files(before)[MODEL])
        add_alias["files"][0]["after"] = file["data"]
        assert client.post(REPLAY, json=add_alias).status_code == 422
        assert _snapshot(client) == before

    original.rename(renamed)
    outside = _snapshot(client)
    assert _replay(client, outside, before, MODEL, ("document", "Model")) == before
    assert {path.name for path in original.parent.iterdir()} == {"model.json", "notes.json"}
    assert _replay(client, before, outside, ("document", "Model"), MODEL) == outside
    assert {path.name for path in original.parent.iterdir()} == {"Model.json", "notes.json"}
