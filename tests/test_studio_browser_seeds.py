"""Check browser seeds with Studio's native file creation and registered writer."""

from contextlib import closing
from dataclasses import dataclass
from functools import cache
from importlib import import_module
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import BasedDocument, Project
from feedbax.contracts.project_io import (
    STUDIO_PRESENTATION_FILENAME,
    ProjectConfiguration,
    TextProject,
    dump_text_project,
    parse_text_project_files,
    read_text_project_snapshot,
)
from feedbax.contracts.project_storage import write_project_file
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.project_resolution import compose_document
from feedbax.contracts.studio_project import (
    CreateNamedDocument, PresentationDocument, StudioProjectCreateFiles, StudioProjectMemberNames,
)
from feedbax.desktop.release import AppPaths
from feedbax.examples import load_shipped_projects
from feedbax.host import HostClient
from feedbax.project_folder import BaseReaders, CompileSessions, SavedPlanMemo, SettledProjectPlan, compile_saved_project
from feedbax.web.app import create_app
from feedbax.web.services.project_plan import plan_structure
from tests.support.browser_seed_actions import FileSeed, FolderSeed, HomeSeed, NonSeed
from tests.support.hang import HANG_SECONDS
from tests.support.application_registry import application_registries


_REPO = Path(__file__).resolve().parents[1]
_STUDIO = _REPO / "web" / "e2e" / "studio"
_FIXTURES = _STUDIO / "fixtures"
_MODULE_PREFIX = "web.e2e.studio.fixtures."
_PYTHON_MODULE = re.compile(r"""["']((?:web\.e2e\.studio\.fixtures|tests\.fixtures)\.\w+)["']""")


def _fixture_modules() -> set[str]:
    local = {
        _MODULE_PREFIX + ".".join(path.relative_to(_FIXTURES).with_suffix("").parts)
        for path in _FIXTURES.rglob("*.py") if path.name != "__init__.py"
    }
    referenced = {
        match.group(1) for path in _STUDIO.rglob("*.ts") for match in _PYTHON_MODULE.finditer(path.read_text())
    }
    return local | referenced


def _action_cases():
    for name in sorted(_fixture_modules()):
        module = import_module(name)
        actions = getattr(module, "ACTIONS", None)
        assert isinstance(actions, dict) and actions, f"{name} must declare its fixture actions."
        for key, action in actions.items():
            id = f"{name.rsplit('.', 1)[-1]}:{key}"
            if isinstance(action, NonSeed):
                assert action.reason.strip(), f"{id} must explain why it is not a seed."
                continue
            assert isinstance(action, FileSeed | HomeSeed | FolderSeed), f"Unclassified fixture action {id}."
            assert action.cases, f"{id} needs an offline case."
            for arguments in action.cases:
                suffix = " ".join(arguments)
                yield pytest.param(action, arguments, id=f"{id} {suffix}".rstrip())


@pytest.fixture(scope="module")
def registries():
    return StoredRegionRegistries(application_registries())


@pytest.fixture(autouse=True)
def offline_seed(monkeypatch):
    def refuse_host(*args, **kwargs):
        pytest.fail("Browser seed actions must run without a Host.")

    monkeypatch.setattr(HostClient, "_exchange", refuse_host)


def _write(registries: StoredRegionRegistries, text: TextProject) -> dict[str, bytes]:
    return dump_text_project(text.project, text.configuration, registries=registries)


def _member_bytes(files: dict[str, bytes]) -> dict[str, bytes]:
    return {name: data for name, data in files.items() if name.startswith(("documents/", "steps/"))}


@cache
def _map_drawer() -> subprocess.Popen[str]:
    """Draws a project's map for each line written to it, until its input closes as these tests end."""
    bun = shutil.which("bun")
    assert bun, "The map check draws maps with Bun."
    return subprocess.Popen(
        [bun, "scripts/draw-maps.ts"], cwd=_REPO / "web", stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )


def _check_map(text: TextProject, settled: SettledProjectPlan) -> None:
    """The map drawn from the files, before the plan is read, is the one the plan draws, so nothing moves as it arrives."""
    project, plan = text.project, settled.plan
    if plan.diagnostics or not project.steps:
        return
    documents = project.documents
    composed = {
        name: compose_document(documents.get, name).payload
        for name, document in documents.items() if isinstance(document, BasedDocument)
    }
    structure = plan_structure(settled)
    drawer = _map_drawer()
    assert drawer.stdin is not None and drawer.stdout is not None
    print(json.dumps({
        "saved": {"project": project.model_dump(mode="json", by_alias=True, exclude_unset=True), "composed": composed},
        "names": {
            variant: StudioProjectMemberNames.from_project(named).model_dump(mode="json")
            for variant, named in plan.variant_projects.items()
        },
        "structure": structure.model_dump(mode="json", by_alias=True),
    }), file=drawer.stdin, flush=True)
    drawn = json.loads(drawer.stdout.readline())
    assert drawn["files"] == drawn["plan"]


def _check_planned_requests(text: TextProject, *, require_runnable: bool = False) -> None:
    with closing(CompileSessions()) as sessions:
        settled = compile_saved_project(
            text, application_registries(), project_id="fixture", store=text.store_path, readers=BaseReaders(),
            memo=SavedPlanMemo(started=sessions), publish_models=False,
        )
    plan = settled.plan
    _check_map(text, settled)
    if require_runnable:
        assert plan.requests and not plan.diagnostics, plan.diagnostics
    # A seed can intentionally leave an unfinished step. Every request that Plan does
    # produce still has to be readable by routes that sample trials or open results.
    for request_id, data in plan.requests.items():
        assert decode_request(data, plan.documents.__getitem__).id == request_id


@pytest.mark.real_process("Studio's TypeScript map, drawn by a real Bun process, must match the plan's.")
@pytest.mark.parametrize("name", tuple(load_shipped_projects()))
def test_shipped_example_requests_can_be_read(name, registries, tmp_path):
    configuration = ProjectConfiguration(project="Fixture", store="results")
    files = dump_text_project(load_shipped_projects()[name], configuration, registries=registries)
    _check_planned_requests(parse_text_project_files(tmp_path, files), require_runnable=True)


# Catches: a step based on another drawn without the wires it inherits, or with one it replaced or removed, until the
# plan is read.
@pytest.mark.real_process("Studio's TypeScript map, drawn by a real Bun process, must match the plan's.")
def test_the_map_from_files_follows_base_steps(registries, tmp_path):
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    steps = raw["steps"]

    def based(step, label, **inputs):
        steps[label] = {"kind": steps[step]["kind"], "label": label, "base": {"step": step}, "inputs": inputs}

    based("controller-reaches", "inherits")
    based("inherits", "replaces", subject={"step": "simple-reaches", "checkpoint": "last"})
    based("replaces", "inherits-replaced")
    based("simple-reaches", "continues", checkpoint={"step": "simple-reaches", "checkpoint": "last"})
    based("continues", "restarts", checkpoint=None)
    start = {"path": "checkpoint_initialization"}
    steps["continues"]["deltas"] = [{"layer_id": "start", "patches": [start | {"op": "add", "value": "initialize_from"}]}]
    steps["restarts"]["deltas"] = [{
        "layer_id": "restart", "patches": [start | {"op": "remove"}], "acknowledges_ancestor_paths": [start["path"]],
    }]
    files = dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project="Fixture", store="results"), registries=registries,
    )
    _check_planned_requests(parse_text_project_files(tmp_path, files), require_runnable=True)


def _create_files(root: Path, registries: StoredRegionRegistries, files: object) -> dict[str, bytes]:
    request = StudioProjectCreateFiles.model_validate({"revision": "0" * 64, "files": files})
    documents = {file.id: file.document for file in request.files if isinstance(file, CreateNamedDocument)}
    steps = {file.id: file.step for file in request.files if not isinstance(file, CreateNamedDocument)}
    assert len(documents) + len(steps) == len(request.files), "The seed creates the same file twice."
    written = dump_text_project(
        Project(documents=documents, steps=steps), ProjectConfiguration(project="Fixture", store="results"),
        registries=registries,
    )
    reopened = parse_text_project_files(root, written)
    assert written == _write(registries, reopened)
    _check_planned_requests(reopened)
    return _member_bytes(written)


def _file_envelopes(text: TextProject) -> list[object]:
    files = []
    for relative, data in text.files.items():
        path = Path(relative)
        kind = {"documents": "document", "steps": "step"}.get(path.parts[0])
        if kind:
            files.append({"kind": kind, "id": path.stem, kind: strict_json_loads(data, ref=relative)})
    return files


def _verify_folder(registries: StoredRegionRegistries, root: Path) -> None:
    authored = read_text_project_snapshot(root)
    canonical = _write(registries, authored)
    reopened = parse_text_project_files(root, canonical)
    assert canonical == _write(registries, reopened)
    assert _member_bytes(canonical) == _create_files(root, registries, _file_envelopes(authored))
    presentation = root / STUDIO_PRESENTATION_FILENAME
    if presentation.is_file():
        model = PresentationDocument.model_validate_json(presentation.read_bytes())
        written = write_project_file(model, registries=registries, source=STUDIO_PRESENTATION_FILENAME)
        assert written == write_project_file(
            PresentationDocument.model_validate_json(written), registries=registries, source=STUDIO_PRESENTATION_FILENAME,
        )


@pytest.mark.real_process("Studio's TypeScript map, drawn by a real Bun process, must match the plan's.")
@pytest.mark.parametrize(("action", "arguments"), list(_action_cases()))
def test_browser_python_seed(action, arguments, registries, tmp_path):
    if isinstance(action, FileSeed):
        _create_files(tmp_path, registries, action.command(*arguments))
        return
    if isinstance(action, FolderSeed):
        root = tmp_path / "Folder"
        action.command(root, *arguments)
    else:
        home = tmp_path / "home"
        name = action.fixed_project or "Folder"
        arguments = (*(() if action.fixed_project else (name,)), *arguments)
        action.command(str(home), *arguments)
        root = AppPaths.resolve(instance_root=home).web / "projects" / name
        if action.damage is not None:
            with pytest.raises(ValidationError):
                _write(registries, read_text_project_snapshot(root))
            return
    _verify_folder(registries, root)


def _dump_seeds(*arguments: str) -> object:
    bun = shutil.which("bun")
    assert bun, "The seed gate builds the TypeScript seeds with Bun."
    done = subprocess.run(
        [bun, "scripts/dump-seeds.ts", *arguments], cwd=_REPO / "web", capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def typescript_seeds() -> dict[str, object]:
    """The files of every registered TypeScript seed, by sample id, from one Bun run for the plan and one for the files."""
    plan = _dump_seeds("bases")
    bases = {}
    for base in plan["bases"]:
        action = import_module(base["module"]).ACTIONS[base["action"]]
        assert isinstance(action, FileSeed), f"{base['module']}:{base['action']} is not a file seed."
        key = json.dumps([base["module"], base["action"], *base["arguments"]], separators=(",", ":"))
        bases[key] = json.loads(json.dumps(action.command(*base["arguments"])))
    with tempfile.NamedTemporaryFile("w", suffix=".json") as given:
        json.dump(bases, given)
        given.flush()
        files = _dump_seeds("files", given.name)
    assert sorted(files) == sorted(plan["samples"]) and files, "Bun made files for exactly the registered samples."
    return files


@pytest.mark.real_process("Bun must really build the TypeScript seeds and draw their map.")
def test_browser_typescript_seeds(typescript_seeds, registries, tmp_path):
    """Every sample is one test, as its ids come from Bun, which collection does not start."""
    refused = {}
    for name, files in typescript_seeds.items():
        (tmp_path / name).mkdir()
        try:
            _create_files(tmp_path / name, registries, files)
        except Exception as error:
            refused[name] = f"{type(error).__name__}: {error}"
    assert not refused, "\n".join(f"{name}: {why}" for name, why in refused.items())


@dataclass(frozen=True)
class _DocumentPayload:
    schema: str


@dataclass(frozen=True)
class _StepPayload:
    pass


_JSON_PAYLOAD_ROLES: dict[str, _DocumentPayload | _StepPayload] = {
    "velocity-analysis.json": _DocumentPayload(ANALYSIS_SCHEMA),
    "velocity-summary.report.json": _DocumentPayload("feedbax.report_document.v1"),
    "velocity-report-step.json": _StepPayload(),
}
_JSON_FIXTURES = tuple(sorted(_FIXTURES.rglob("*.json")))


@pytest.mark.real_process("Studio's TypeScript map, drawn by a real Bun process, must match the plan's.")
@pytest.mark.parametrize("path", _JSON_FIXTURES, ids=lambda path: str(path.relative_to(_FIXTURES)))
def test_browser_json_seed(path, registries, tmp_path):
    relative = str(path.relative_to(_FIXTURES))
    value = strict_json_loads(path.read_bytes(), ref=relative)
    match _JSON_PAYLOAD_ROLES.get(relative):
        case _DocumentPayload(schema):
            files = [{
                "kind": "document", "id": "fixture",
                "document": {"schema": schema, "label": "Fixture", "payload": value},
            }]
        case _StepPayload():
            files = [{"kind": "step", "id": "fixture", "step": value}]
        case None:
            files = value if isinstance(value, list) else [value]
    _create_files(tmp_path, registries, files)


def test_browser_json_payload_roles_point_to_fixtures():
    assert _JSON_PAYLOAD_ROLES.keys() <= {str(path.relative_to(_FIXTURES)) for path in _JSON_FIXTURES}


def test_browser_evaluate_expression_argument_survives_repair(tmp_path):
    from web.e2e.studio.fixtures.evaluate_authoring import TARGET_Y, files

    app = create_app(projects_dir=tmp_path)
    with TestClient(app) as client:
        created = client.post("/api/op/newProject", json={"name": "evaluate-fixture"})
        assert created.status_code == 200, created.text
        snapshot = created.json()["snapshot"]
        project_id = snapshot["project_id"]
        route = f"/api/projects/{project_id}"
        for file in files():
            reply = client.post(f"{route}/op/createProjectFiles", json={"revision": snapshot["revision"], "files": [file]})
            assert reply.status_code == 200, reply.text
            snapshot = reply.json()

        folders = app.state.project_folders
        plan = folders.read_plan(project_id, revision=snapshot["revision"]).plan
        assert [(problem.code, problem.row) for problem in plan.diagnostics] == [
            ("authored_graph_variation", "seed=control"),
        ]
        before = {run.key: run.request_id for run in plan.runs}
        edit = client.patch(route, json={"revision": snapshot["revision"], "files": [{
            "address": {"kind": "step", "id": "conditions"},
            "patches": [{"op": "remove", "path": "/sweep/exceptions/raw-control/patches/params.variation/value/raw-mass"}],
        }]})
        assert edit.status_code == 200, edit.text
        snapshot = edit.json()
        conditions = snapshot["steps"]["conditions"]
        patch = conditions["sweep"]["exceptions"]["raw-control"]["patches"]["params.variation"]
        assert patch["value"] == {"row-y": {"op": "replace", "path": TARGET_Y, "value": 0.04}}

        plan = folders.read_plan(project_id, revision=snapshot["revision"]).plan
        assert not plan.diagnostics
        (control,) = (run for run in plan.runs if run.key.row == "seed=control")
        assert {run.key: run.request_id for run in plan.runs if run.key != control.key} == before
        request = decode_request(plan.requests[control.request_id], plan.documents.__getitem__)
        (task,) = (edit["value"] for edit in request.spec.params["variation"] if edit["path"] == "task")
        (target,) = (variable["value"] for variable in task["variables"] if variable["id"] == "target")
        assert [(part["value"], part["unit"]) for part in target["args"]] == [(0.18, "m"), (0.04, "m")]
