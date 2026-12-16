"""Require every managed command to honor the shared CLI output contract."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from feedbax.bin.project_commands import PROJECT_COMMANDS
from feedbax.cli import main
from feedbax.contracts.jobs import (
    StudioJobStopItem,
    StudioJobSubmission,
    StudioSavedTrainRuns,
)
from feedbax.contracts.refusal import Refusal, declared_refusals
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project import Project, step_text
from feedbax.contracts.project_io import (
    STUDIO_WRITE_LOCK_FILENAME,
    ProjectConfiguration,
    dump_text_project,
    read_text_project_snapshot,
)
from feedbax.contracts.project_sweep import Sweep
from feedbax.contracts.studio_authoring import AuthoringCatalog, StudioAuthoringCatalog
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.store_check import CheckResult, ProjectScope
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import compile_project
from feedbax.contracts.refusal import Refused, RevisionChanged
from feedbax.project_location import ProjectFolderLocation
from feedbax.web.app import create_app
from feedbax.host import HostClient
from tests.support.refusals import written_refusals
from tests.support.application_registry import application_regions, application_registries
from tests.support.checked_runs import whole_train_runs
from tests.support.commands import command
from tests.support.host import ended
from tests.support.store_opens import opened
from tests.support.managed_train_fixture import managed_train_project
from tests.support.store_damage import writable_store_object
from tests.support.inline_host import deliveries_held
from tests.support.text_project_plan_cli import _edit, write_walkthrough
from tests.support.saved_project import save_project

pytest_plugins = ["tests.support.held_outputs"]


@pytest.fixture
def host(inline_host):
    """The inline Host, whose jobs stay assigned and are stopped at their first checkpoint when the test ends."""
    with deliveries_held():
        yield inline_host
        if live := [job["id"] for job in inline_host.jobs() if job["outcome"] is None]:
            inline_host.stop(live, "checkpoint")


@pytest.fixture
def check(backend_at, tmp_path_factory):
    """``feedbax check <args>`` in a backend whose projects folder does not hold the checked project."""
    state = backend_at(tmp_path_factory.mktemp("projects"))
    return lambda *args, **options: command(state, "check", *args, **options)


def _write_advice_project(root, documents, *, initialize_store=True):
    project = Project.model_validate({"documents": documents})
    files = dump_text_project(project, ProjectConfiguration(project="study", store="results"), registries=application_regions())
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if initialize_store:
        ImmutableArtifactBlobProvider(root / "results").store_object(b"family advice check")


def test_check_advises_on_unrolled_families_without_writing_files(tmp_path, check):
    def document(schema, label, payload):
        return {"schema": schema, "label": label, "payload": payload}

    def entry(label, value, *, scale=1, target="gain"):
        return {
            "label": label,
            "task_variables": {"load": {"label": "Load", "type": {"base": "real"}, "value": value}},
            "differences": {f"/interior/components/{target}/fields/scale": {"value": scale}},
        }

    def trial(label, position, *, epoch="move"):
        return {"label": label, "variables": {"position": position}, "epoch_steps": {epoch: 5}}

    documents = {
        "cost": document(STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, "Cost", {"id": "cost", "terms": {
            "early": {"label": "Early", "measure": "x * 2", "weight": 1},
            "late": {"label": "Late", "measure": "x * 4"},
            "other_signal": {"measure": "y * 6"},
            "other_literal_type": {"measure": "x * 6.5"},
            "other_unit": {"measure": "x * 6 s"},
            "other_reduction": {"measure": "x * 6", "reduction": "last"},
            "draft": {"measure": "x + "},
            "family": {"label": "Movement", "measure": "x * k", "over": {"k": "1..10"}},
        }}),
        "bank": document(SET_DOCUMENT_SCHEMA_ID, "Bank", {"entries": {
            "low": entry("Low", "2 * bias"),
            "high": entry("High", "4 * bias"),
            "other_target": entry("Other target", "6 * bias", target="other"),
            "other_difference": entry("Other difference", "6 * bias", scale=2),
            "family": entry("Gain", "k * bias") | {"over": {"k": "1..10"}},
        }}),
        "cohort": document(STORED_TASK_DOCUMENT_SCHEMA_ID, "Cohort", {
            "id": "cohort",
            "variables": {"position": {"label": "Position", "type": {"base": "real", "shape": [2]}, "value": "[0, 0]"}},
            "epochs": {name: {"label": name, "end": {"kind": "length", "length": "5 st"}}
                       for name in ("move", "hold")},
            "signals": {},
            "validation_trials": {
                "near": trial("Near", "[0, 1]"),
                "far": trial("Far", "[3, 5]"),
                "other_epoch": trial("Other epoch", "[4, 5]", epoch="hold"),
                "other_shape": trial("Other shape", "[4, 5, 6]"),
                "family": trial("Trial", "[k, 0]") | {"over": {"k": "1..10"}},
            },
        }),
    }
    _write_advice_project(tmp_path, documents)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    code, out, err = check(tmp_path, "--json")
    assert code == 0
    assert err == ""
    result = CheckResult.model_validate_json(out)
    assert not result.findings and result.scope == ProjectScope(kind="project")
    expected = {
        ("documents/cost.json", "/payload/terms", ("early", "late")),
        ("documents/bank.json", "/payload/entries", ("low", "high")),
        ("documents/cohort.json", "/payload/validation_trials", ("near", "far")),
    }
    assert {(item.address, item.path, item.members) for item in result.advice} == expected
    assert all(item.count == 2 and item.code == "unrolled_member_family" for item in result.advice)
    code, out, err = check(cwd=tmp_path)
    assert code == 0
    assert err == ""
    assert len(out.splitlines()) == 3
    for item in result.advice:
        assert f"Advice {item.address}:{item.path} {item.detail}" in out
    after = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert after.pop(Path(STUDIO_WRITE_LOCK_FILENAME)) == b""
    assert after == before


def test_check_locates_unrolled_family_in_a_fresh_based_project(tmp_path, check):
    schema = STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
    _write_advice_project(tmp_path, {
        "base": {"schema": schema, "label": "Base", "payload": {
            "id": "cost", "terms": {"first": {"measure": "x * 2"}},
        }},
        "second": {"schema": schema, "label": "Second", "base": {"document": "base"}, "differences": {
            "/terms/second": {"value": {"measure": "x * 4"}},
        }},
        "copy": {"schema": schema, "label": "Copy", "base": {"document": "second"}},
    }, initialize_store=False)

    code, out, err = check(tmp_path, "--json")
    assert code == 0
    assert err == ""
    report = CheckResult.model_validate_json(out)
    assert report.scope == ProjectScope(kind="project") and not report.findings
    (item,) = report.advice
    assert (item.address, item.path, item.members, item.count) == (
        "documents/second.json", "/differences/~1terms~1second", ("first", "second"), 2,
    )
    store = tmp_path / "results"
    assert not store.exists()
    code, out, err = check(tmp_path, "--attempt", "missing", "--json")
    assert code == 2
    assert out == "" and written_refusals(err)[0].code == "project_file_unavailable"
    assert not store.exists()
    store.mkdir()
    code, out, err = check(tmp_path, "--store", "--json")
    assert code == 2
    assert out == "" and written_refusals(err)[0].code == "project_file_unavailable"
    assert not tuple(store.iterdir())


def test_check_reports_individual_restatements_in_saved_project_files(tmp_path, check, monkeypatch):
    from feedbax.application import project_parsimony

    deletions = []
    monkeypatch.setattr(project_parsimony, "without_authored_key", lambda value, path, _delete=(
        project_parsimony.without_authored_key
    ): deletions.append(path) or _delete(value, path))
    schema = STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
    project = Project.model_validate({
        "documents": {
            "base": {"schema": schema, "label": "Base", "payload": {
                "id": "cost", "terms": {"first": {"measure": 1}},
            }},
            "second": {"schema": schema, "label": "Second", "base": {"document": "base"}, "differences": {
                "/terms/first/enabled": {"value": True},
            }},
        },
        "steps": {"train": {"kind": "train", "label": "Train", "base": {"inline": {}}}},
    })
    files = dump_text_project(project, ProjectConfiguration(project="study", store="results"), registries=application_regions())
    legacy = {name: json.loads(data) for name, data in files.items()}
    legacy["study.feedbax"].update(sweep=None, variants=[])
    legacy["steps/train.json"]["sweep"] = {"axes": {}}
    legacy["documents/base.json"]["payload"]["terms"]["first"]["enabled"] = True
    legacy_bytes = {name: json.dumps(value).encode() for name, value in legacy.items()}
    for name, data in legacy_bytes.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    code, out, err = check(tmp_path, "--json")
    assert code == 0
    result = CheckResult.model_validate_json(out)
    assert {(item.code, item.address, item.path) for item in result.advice} == {
        ("restated_default", "study.feedbax", "/sweep"),
        ("restated_default", "study.feedbax", "/variants"),
        ("restated_default", "steps/train.json", "/sweep"),
        ("restated_default", "documents/base.json", "/payload/terms/first/enabled"),
    }
    assert len(deletions) == 4, "only the keys the writer leaves out are read without themselves"
    assert {name: (tmp_path / name).read_bytes() for name in legacy_bytes} == legacy_bytes
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    deletions.clear()
    code, out, err = check(tmp_path, "--json")
    assert code == 0
    assert not CheckResult.model_validate_json(out).advice
    assert not deletions


@pytest.mark.parametrize("with_variants", [False, True])
def test_check_can_resave_a_declaration_without_changing_its_project(tmp_path, backend_at, tmp_path_factory, with_variants):
    project = managed_train_project()
    if with_variants:
        project.sweep = Sweep.model_validate({"rows": {"first": {}, "second": {"patches": {
            "steps.train.base.inline.training_config.n_batches": {"value": 3},
        }}}})
    configuration = ProjectConfiguration(
        project="study", store="study-results", settings={"example_label": "Study", "custom": {"sample": 6}},
    )
    original = dump_text_project(project, configuration, registries=application_regions())
    name = "study.feedbax"
    path = tmp_path / name
    declaration = json.loads(original[name])
    if not with_variants:
        declaration.update(sweep=None, variants=[])
    old = json.dumps(declaration).encode()
    for file, data in (original | {name: old}).items():
        target = tmp_path / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    state = backend_at(tmp_path_factory.mktemp("projects"))
    folders = state.project_folders
    before = folders.read_native(tmp_path)
    plan = compile_project(before.project, application_registries())
    requests = {run.key: run.request_id for run in plan.runs}
    assert len(requests) == (2 if with_variants else 1) and not plan.diagnostics

    code, out, err = command(state, "check", path, "--attempt", "some-run", "--fix-declaration", "--json")
    assert code == 2
    assert written_refusals(err)[0].code == "invalid_arguments"
    assert path.read_bytes() == old
    code, out, err = command(state, "check", path, "--fix-declaration", "--json")
    assert code == 0
    report = CheckResult.model_validate_json(out)
    assert not err and not report.findings
    assert not any(advice.code == "restated_default" and advice.address == name for advice in report.advice)

    after = read_text_project_snapshot(tmp_path)
    assert after.files == original
    assert after.configuration == before.configuration
    assert after.manifest == before.manifest
    assert {run.key: run.request_id for run in compile_project(after.project, application_registries()).runs} == requests
    assert folders.open_native_folder(tmp_path)[0].snapshot.revision == after.revision
    resaved = folders.read_native(tmp_path)
    assert folders.resave_declaration(resaved) is resaved
    with pytest.raises(Refused) as changed:
        folders.resave_declaration(before)
    assert isinstance(changed.value.refusals[0], RevisionChanged)
    assert path.read_bytes() == original[name]


def test_managed_commands_share_http_contracts_and_exit_codes(host, tmp_path, monkeypatch, capsys, backend_at):
    monkeypatch.setenv("FEEDBAX_ACTOR_LABEL", "environment actor")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    projects = tmp_path / "projects"
    walkthrough = projects / "reaching"
    _, files = write_walkthrough(walkthrough)
    train = tmp_path / "external" / "managed checkout"
    declaration = train / "managed.feedbax"
    save_project(train, managed_train_project(), name="managed")

    baseline = tmp_path / "review.json"
    declared_store = ImmutableArtifactBlobProvider(train / "results")
    payload = declared_store.store_object(b"integrity witness")
    cases = {
        "check": (CheckResult, (str(declaration), "--store")),
        "plan": (StudioSavedTrainRuns, (str(walkthrough), "--out", str(baseline))),
        "status": (StudioSavedTrainRuns, (str(walkthrough / "reaching.feedbax"),)),
        "run": (StudioJobSubmission, (str(declaration), "train", "--label", "explicit actor")),
        "describe": (AuthoringCatalog, ()),
    }
    assert cases.keys() == PROJECT_COMMANDS.keys() - {"store", "resume", "stop", "side-run", "result", "jobs", "help", "compare", "analysis"}

    state = backend_at(projects, host=HostClient(host.root, interpreter=None))

    def call(args, expected_exit, response=None):
        if args[0] in PROJECT_COMMANDS:
            code, out, err = command(state, *args)
        else:
            code = main(args)
            out, err = capsys.readouterr()
        assert code == expected_exit
        if response is None:
            assert out == ""
            payload = None
        else:
            payload = response.model_validate_json(out)
            assert len(out.splitlines()) == 1
        return payload, written_refusals(err)

    def comparable_status(view):
        # Studio includes trial-condition previews for editing.
        return view.model_dump(exclude={"window_map": {"rows": {"__all__": {"evaluation_conditions"}}}})

    results = {}
    for name in cases:
        model, args = cases[name]
        with pytest.raises(SystemExit) as help_exit:
            main([name, "--help"])
        assert help_exit.value.code == 0
        capsys.readouterr()
        _, problems = call([name, "--not-a-real-flag", "--json"], 2)
        (problem,) = problems
        assert problem.code == "invalid_arguments"
        assert problem.at.path == "--not-a-real-flag"
        assert "suggest" not in problem.detail and "did you mean" not in problem.detail
        results[name], problems = call([name, *args, "--json"], 0, model)
        assert problems == []

    _, problems = call(["pla", "--json"], 2)
    assert [problem.code for problem in problems] == ["unknown_command"]
    assert results["check"].scope.verified_bytes == payload.size_bytes
    assert results["check"].scope.verified_objects == 1
    _, problems = call(["check", str(declaration), "--attempt", "absent", "--json"], 2)
    assert "No committed receipt" in problems[0].detail
    before_damage, problems = call(["check", str(declaration), "--store", "--json"], 0, CheckResult)
    assert not problems
    object_path = declared_store.object_path(payload)
    with writable_store_object(object_path):
        original = object_path.read_bytes()
        altered = b"x" * len(original)
        try:
            object_path.write_bytes(altered)
            damaged, problems = call(["check", str(declaration), "--store", "--json"], 1, CheckResult)
            assert damaged.scope.verified_objects == before_damage.scope.verified_objects - 1
            assert not problems and [finding.address for finding in damaged.findings] == [payload.object_id]
            assert object_path.read_bytes() == altered
        finally:
            object_path.write_bytes(original)
    # The damage stays recorded, and a project check reports it, until a Store check settles it.
    recorded, problems = call(["check", str(declaration), "--json"], 1, CheckResult)
    assert not problems and [finding.address for finding in recorded.findings] == [payload.object_id]
    call(["check", str(declaration), "--store", "--json"], 0, CheckResult)
    assert call(["check", str(declaration), "--json"], 0, CheckResult)[1] == []

    plan = results["plan"]
    status = results["status"]
    assert plan.window_map is not None and status.window_map is not None
    assert plan.window_map.requests == status.window_map.requests
    assert {request.request_id.partition(":")[0] for request in plan.window_map.requests} == {
        "train", "evaluate", "analyze", "render", "report",
    }
    assert not (walkthrough / "results").exists()
    submission = results["run"]
    assert submission.actor is not None and submission.actor.client == "cli"
    assert submission.actor.label == "explicit actor"
    assert [item.disposition for item in submission.items] == ["admitted"]
    app = create_app(projects_dir=projects)
    external_status, problems = call(["status", str(declaration), "--json"], 0, StudioSavedTrainRuns)
    assert not problems
    with TestClient(app) as client:
        folders = app.state.project_folders
        opened = folders.open_native_selection(folders.locations.document(declaration), declaration=declaration.name)
        assert opened.snapshot.project_id == submission.project_id
        studio_status = StudioSavedTrainRuns.model_validate(
            whole_train_runs(client, walkthrough.name, read_text_project_snapshot(walkthrough).revision),
        )
        assert comparable_status(studio_status) == comparable_status(status)
        external = whole_train_runs(client, opened.snapshot.project_id, opened.snapshot.revision)
        assert comparable_status(StudioSavedTrainRuns.model_validate(external)) == comparable_status(external_status)
        (attempt,) = external_status.rows[0].attempts
        assert attempt.job_id == submission.items[0].job_id
        response = client.get("/api/projects/authoring/catalog")
        assert response.status_code == 200
        studio_catalog = StudioAuthoringCatalog.model_validate(response.json())
        assert studio_catalog.analyze_inputs == results["describe"].analyze_inputs

    selected, problems = call(["describe", "step:report", "--json"], 0, AuthoringCatalog)
    assert problems == []
    assert selected.step_payloads == {"report": results["describe"].step_payloads["report"]}
    assert selected.document_families == selected.registries == {}
    _, problems = call(["describe", "step:missing", "--json"], 2)
    assert [(problem.code, problem.at.path) for problem in problems] == [("unknown_selector", "step:missing")]

    check_args = ["plan", str(walkthrough), "--json", "--check", str(baseline)]
    unchanged, problems = call(check_args, 0, StudioSavedTrainRuns)
    assert not problems
    assert unchanged.review and {entry.state for entry in unchanged.review} == {"unchanged"}

    _edit(
        walkthrough, files, "velocity-report",
        lambda doc: doc["blocks"][0].update(markdown="Edited interpretation."),
    )
    drift, problems = call(check_args, 1, StudioSavedTrainRuns)
    assert not problems and drift.review
    (changed,) = (entry for entry in drift.review if entry.state == "changed")
    assert changed.key.step == "report" and changed.path == "payload.blocks.0.markdown"

    _, problems = call(["run", str(walkthrough), "report", "--json"], 2)
    (unconfirmed,) = problems
    assert (unconfirmed.code, unconfirmed.at.path) == ("runs_unconfirmed", "/runs")
    assert "train" in {run.step for run in unconfirmed.runs}
    assert not host.jobs(project=ProjectFolderLocation.selected(walkthrough).project_id)

    _edit(
        walkthrough, files, "velocity-analysis",
        lambda doc: doc["operations"]["align"].update(operation="feedbax.unknown"),
    )
    separate_store = ImmutableArtifactBlobProvider(walkthrough / "results")
    separate_store.store_object(b"independent of Plan compilation")
    checked, problems = call(["check", str(walkthrough), "--store", "--json"], 0, CheckResult)
    assert checked.scope.verified_objects == 1 and problems == []
    project_errors = {}
    for name in cases.keys() - {"describe", "check"}:
        if name == "run":
            submission, problems = call([name, str(walkthrough), "--json", "--start-long"], 1, StudioJobSubmission)
            refused = {item.run_key for item in submission.items if item.disposition == "rejected"}
            assert refused == {'["default","analyze","default"]'}, submission.items
            problems = [problem for problem in problems if problem.code != "admission_rejected"]
            result = None
        else:
            result, problems = call([name, str(walkthrough), "--json"], 2, cases[name][0])
        project_errors[name] = problems
        assert any(
            problem.at.file == "steps/analyze.json"
            and problem.at.path == "payload.operations.align.operation"
            for problem in problems
        )
        if result is not None:
            assert result.window_map is not None
            assert result.window_map.problems[:len(problems)] == problems
    assert project_errors["plan"] == project_errors["status"] == project_errors["run"]

    (walkthrough / "steps/report.json").unlink()
    removed, _ = call(check_args, 2, StudioSavedTrainRuns)
    assert removed.review and any(
        entry.state == "removed" and entry.key.step == "report" for entry in removed.review
    )


def test_check_advises_on_sibling_steps_that_differ_in_one_place(tmp_path, check):
    def evaluate(label, subject, *, seed=1, base=None, **inputs):
        inline = {"evaluation_type": "feedbax.rollout", "params": {"seed": seed}}
        return {
            "kind": "evaluate", "label": label, "base": base or {"inline": inline},
            "inputs": {"subject": {"kind": "loaded_model", "source": {"document": subject}}} | inputs,
        }

    def analyze(label, model, reads):
        return {
            "kind": "analyze", "label": label, "base": {"inline": {"elements": {}}},
            "inputs": {"model": {"kind": "loaded_model", "source": {"document": model}}, "states": {"step": reads}},
        }

    project = Project.model_validate({"steps": {
        "fast": evaluate("Fast", "fast-ensemble"),
        "slow": evaluate("Slow", "slow-ensemble"),
        "slow-copy": evaluate("Slow copy", "copy-ensemble", base={"step": "slow"}),
        "noisy": evaluate("Noisy", "slow-ensemble", seed=2),
        "other": evaluate("Other", "other-ensemble", seed=3),
        "fast-states": analyze("Fast states", "fast-ensemble", "fast"),
        "slow-states": analyze("Slow states", "slow-ensemble", "slow"),
        "crossed-states": analyze("Crossed states", "other-ensemble", "noisy"),
    }})
    files = dump_text_project(project, ProjectConfiguration(project="study", store="results"), registries=application_regions())
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)

    code, out, err = check(tmp_path, "--json")
    assert code == 0
    report = CheckResult.model_validate_json(out)
    found = {(item.path, frozenset(item.members)) for item in report.advice if item.code == "sibling_steps"}
    assert {members for _, members in found} == {
        frozenset({"fast", "slow", "slow-copy", "noisy"}), frozenset({"fast-states", "slow-states"}),
    }
    assert ("/inputs/model", frozenset({"fast-states", "slow-states"})) in found


def test_check_names_grouped_steps_by_path_and_reports_a_redundant_label_on_its_group(tmp_path, check):
    """Caught: advice names two steps of one label in different groups alike, or a redundant label's group is not
    returned as its path."""
    def evaluate(label, group, subject):
        return {
            "kind": "evaluate", "label": label, "group": group,
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {"seed": 1}}},
            "inputs": {"subject": {"kind": "loaded_model", "source": {"document": subject}}},
        }

    project = Project.model_validate({"steps": {
        "fast": evaluate("Responses", ["Study", "Fast"], "fast-ensemble"),
        "slow": evaluate("Responses", ["Study", "Slow"], "slow-ensemble"),
        "overview": evaluate("Study overview", ["Study"], "other-ensemble"),
    }})
    save_project(tmp_path, project, name="study")

    code, out, err = check(tmp_path, "--json")
    assert code == 0
    raw = json.loads(out)
    siblings = [item for item in raw["advice"] if item["code"] == "sibling_steps"]
    assert any({"fast", "slow"} <= set(item["members"]) for item in siblings)
    detail = next(item["detail"] for item in siblings if {"fast", "slow"} <= set(item["members"]))
    assert step_text(["Study", "Fast"], "Responses") in detail and step_text(["Study", "Slow"], "Responses") in detail
    redundant = [item for item in raw["advice"] if item["code"] == "redundant_label"]
    assert [(item["rule"], item["group"], item["members"]) for item in redundant] == [
        ("group_name", ["Study"], ["overview"]),
    ]


def test_run_until_and_resume_stop_and_resume_a_train_from_the_command_line(inline_host, tmp_path, backend_at):
    from feedbax.host import HostClient
    from tests.support.host import ended

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def call(*args):
        code, out, err = command(state, *args)
        if "--json" not in args:
            return code, out, err
        return code, out, written_refusals(err)

    def attempt():
        code, out, _ = call("status", declaration, "--json")
        (row,) = StudioSavedTrainRuns.model_validate_json(out).rows
        return row.attempts[-1]

    code, _, problems = call("run", declaration, "train", "--until", "0", "--json")
    assert code == 2 and problems[0].code == "invalid_arguments"

    code, out, _ = call("run", declaration, "train", "--until", "5", "--json")
    assert code == 0
    first = StudioJobSubmission.model_validate_json(out).items[0].job_id
    assert ended(inline_host, first)["state"] == "stopped"
    stopped = attempt()
    assert (stopped.job_id, stopped.status.value, stopped.progress.completed) == (first, "stopped", 5)

    code, _, problems = call("resume", declaration, "train", "--until", "5", "--json")
    assert code == 1 and [(problem.code, problem.run.step) for problem in problems] == [("cannot_resume", "train")]
    code, _, problems = call("resume", declaration, "missing", "--json")
    assert code == 2 and problems[0].code == "unknown_run"

    code, out, _ = call("resume", declaration, "train", "--until", "10")
    assert code == 0
    second = out.split()[-1]
    assert ended(inline_host, second)["checkpoint"]["completed_updates"] == 10
    code, out, err = call("resume", declaration, "train")
    assert code == 0, (out, err)
    assert ended(inline_host, out.split()[-1])["state"] == "succeeded"
    assert attempt().status.value == "succeeded"
    code, _, problems = call("resume", declaration, "train", "--json")
    assert code == 1 and problems[0].code == "cannot_resume"


def test_a_live_run_is_stopped_and_force_stopped_from_the_command_line(host, tmp_path, backend_at):
    """Caught: no command stopped a run, so an agent could not end one it had started."""
    from tests.support.host import job_row

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    state = backend_at(projects, host=HostClient(host.root, interpreter=None))

    def call(*args):
        code, out, err = command(state, *args)
        return code, out, written_refusals(err) if code else err

    code, _, problems = call("stop", declaration, "train", "--json")
    assert (code, problems[0].code) == (1, "nothing_to_stop")
    code, out, _ = call("run", declaration, "train", "--json")
    assert code == 0
    (item,) = StudioJobSubmission.model_validate_json(out).items

    code, out, _ = call("stop", declaration, "train")
    assert code == 0 and out.split()[-1] == item.job_id
    assert job_row(host, item.job_id)["stop_mode"] == "checkpoint"
    code, out, _ = call("stop", declaration, "train", "--force", "--json")
    assert code == 0 and StudioJobStopItem.model_validate_json(out).job_id == item.job_id
    assert job_row(host, item.job_id)["stop_mode"] == "force"


def test_resume_of_a_stopped_train_whose_request_has_a_result_here_is_refused_at_admission(
    inline_host, tmp_path, backend_at,
):
    """Caught: between a success of a request and the next read that ends the stopped attempt's held record, a Resume
    of that attempt was admitted and ran the request again."""
    from feedbax.bin.project_commands import CommandBackend
    from feedbax.contracts.refusal import Place, Refused, RunHasResult
    from feedbax.jobs import resumed_run
    from tests.support.host import ended

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    code, out, _ = command(state, "run", declaration, "train", "--until", "5", "--json")
    assert code == 0
    stopped = StudioJobSubmission.model_validate_json(out).items[0].job_id
    assert ended(inline_host, stopped)["state"] == "stopped"
    code, out, _ = command(state, "run", declaration, "train", "--json")
    assert code == 0
    assert ended(inline_host, StudioJobSubmission.model_validate_json(out).items[0].job_id)["state"] == "succeeded"

    view = CommandBackend(state, Path.cwd(), {}).read_project(declaration)
    (key,) = [run.key for run in view.settled.plan.runs if run.kind == "train"]
    with pytest.raises(Refused) as refused:
        state.job_service.resume(resumed_run(view.settled, key), stopped, "late", guards=())
    (refusal,) = refused.value.refusals
    assert isinstance(refusal, RunHasResult) and refusal.run.step == "train"
    assert refusal.text() == f"{Place(variant=key.variant, step=key.step, row=key.row).key()} already has a result. A result is not resumed."
    assert not re.search(r"[0-9a-f]{12}", refusal.text())



def test_run_again_until_an_update_after_a_result_resumes_to_the_end(inline_host, tmp_path, backend_at):
    """Caught: a Run Again stopped by Run Until after its request had a result could not be resumed, since the result
    it was admitted over refused the Resume; or its resumed continuation could not be resumed in turn."""
    from tests.support.host import ended

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def submitted(*args):
        code, out, err = command(state, *args, "--json")
        assert code == 0, (out, err)
        return ended(inline_host, StudioJobSubmission.model_validate_json(out).items[0].job_id)

    assert submitted("run", declaration, "train")["state"] == "succeeded"
    assert submitted("run", declaration, "train", "--again", "--until", "5")["state"] == "stopped"
    for until, state_after in ((("--until", "10"), "stopped"), ((), "succeeded")):
        code, out, err = command(state, "resume", declaration, "train", *until)
        assert code == 0, (out, err)
        last = ended(inline_host, out.split()[-1])
        assert last["state"] == state_after, last["outcome"]
    assert last["checkpoint"]["completed_updates"] == 15


def test_resume_of_a_stopped_train_whose_own_continuation_succeeded_is_refused(inline_host, tmp_path, backend_at):
    """Caught: a stopped attempt whose Resume had already made the request's result could be resumed again."""
    from feedbax.bin.project_commands import CommandBackend
    from feedbax.contracts.refusal import Refused, RunHasResult
    from feedbax.jobs import resumed_run
    from tests.support.host import ended

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    code, out, _ = command(state, "run", declaration, "train", "--until", "5", "--json")
    assert code == 0
    stopped = StudioJobSubmission.model_validate_json(out).items[0].job_id
    assert ended(inline_host, stopped)["state"] == "stopped"
    code, out, err = command(state, "resume", declaration, "train")
    assert code == 0, (out, err)
    assert ended(inline_host, out.split()[-1])["state"] == "succeeded"

    view = CommandBackend(state, Path.cwd(), {}).read_project(declaration)
    (key,) = [run.key for run in view.settled.plan.runs if run.kind == "train"]
    with pytest.raises(Refused) as refused:
        state.job_service.resume(resumed_run(view.settled, key), stopped, "again", guards=())
    assert [type(refusal) for refusal in refused.value.refusals] == [RunHasResult]

def test_resume_of_a_collected_machine_attempt_admitted_over_the_standing_result_continues_it(
    inline_host, tmp_path, backend_at,
):
    """Caught: `feedbax resume` of an attempt collected from a machine, a Run Again stopped by Run Until after its
    request had a result, read no custody record of what it was admitted over, and was refused as though that result
    had arrived after it."""
    from uuid import uuid4

    from feedbax.bin.project_commands import CommandBackend
    from feedbax.jobs import resumed_run
    from tests.support.commands import backend
    from tests.support.failed_openings import CountedOwner, FailedOpenings
    from tests.support.inline_host import inline_host_at

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=15), name="managed")
    machine = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def submitted(state, host, *args):
        code, out, err = command(state, *args, "--json")
        assert code == 0, (out, err)
        return ended(host, StudioJobSubmission.model_validate_json(out).items[0].job_id)

    assert submitted(machine, inline_host, "run", declaration, "train")["state"] == "succeeded"
    attempt = submitted(machine, inline_host, "run", declaration, "train", "--again", "--until", "5")
    assert attempt["state"] == "stopped"
    view = CommandBackend(machine, Path.cwd(), {}).read_project(declaration)
    (key,) = [run.key for run in view.settled.plan.runs if run.kind == "train"]
    controller = FailedOpenings(tmp_path / "controller")
    controller.history.record_custody(
        uuid4(), attempt, store=resumed_run(view.settled, key).store, sha256="0" * 64,
    )

    with inline_host_at(tmp_path / "home") as host, backend(
        projects, host=HostClient(host.root, interpreter=None), remote_runs=CountedOwner((controller.driver.root,)),
    ) as here:
        code, out, err = command(here, "resume", declaration, "train", "--json")
        assert code == 0, (out, err)
        resumed = ended(host, json.loads(out)["job_id"])
    assert resumed["state"] == "succeeded", resumed["outcome"]
    assert resumed["checkpoint"]["completed_updates"] == 15


def _listed_outputs(state, project, *addresses):
    from feedbax.contracts.result_keeping import StudioResultOutputList

    code, out, err = command(state, "result", "outputs", *addresses, "--project-dir", project, "--json")
    assert code == 0, err
    return {result.address: result for result in StudioResultOutputList.model_validate_json(out).results}


def test_an_evaluates_outputs_are_listed_with_the_receipts_sizes_and_the_steps_that_read_each(
    inline_host, tmp_path, backend_at, monkeypatch,
):
    """Caught: a listing that opens the outputs' bytes, states a size other than the receipt's, or names a step that
    reads only another output as a reader of one it does not read."""
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.evaluate_observations import _STATE, _output, evaluate_reader

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    field = "/v1/task/variable/speed-target"
    projects = tmp_path / "projects"
    save_project(
        ProjectFolderService(projects, application_registries()).root / "rollout",
        evaluate_reader(field, [field, _output("state"), _STATE]),
    )
    project = projects / "rollout"
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    code, out, _ = command(state, "run", project, "--json")
    for item in StudioJobSubmission.model_validate_json(out).items:
        ended(inline_host, item.job_id)

    store = ImmutableArtifactBlobProvider(project / "results")
    with opened(project / "results", monkeypatch) as reads:
        listed = _listed_outputs(state, project, "rollout")["rollout"]
    view = SuccessView(store)
    receipt = view.read_receipt(view.authored_ref(listed.request_id))
    products = receipt.products["states"]
    assert {(item.role, item.name): item.size_bytes for item in listed.outputs} == {
        ("states", product.name): product.recorded.size for product in products
    }
    assert {item.custody for item in listed.outputs} == {"kept"}
    assert {item.name: item.read_by for item in listed.outputs if item.read_by} == {field: ["read"], "summary": ["read"]}
    assert len(listed.outputs) > 2 and "summary" in {item.name for item in listed.outputs}
    assert not reads.keys() & {product.recorded.sha256 for product in products}


def test_an_analyze_output_is_listed_held_while_a_reader_may_run_again_and_not_kept_once_it_has_run(
    inline_host, tmp_path, backend_at, monkeypatch, reader_fails,
):
    """Caught: a listing that calls an output held after the Host released it, or not kept while the Host holds it."""
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.host import ended, wait_until
    from tests.support.held_outputs import PRODUCER, _definition

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    projects = tmp_path / "projects"
    save_project(
        ProjectFolderService(projects, application_registries()).root / "held",
        Project.model_validate(_definition(False)),
    )
    project = projects / "held"
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    code, out, _ = command(state, "run", project, "--json")
    for item in StudioJobSubmission.model_validate_json(out).items:
        ended(inline_host, item.job_id)

    (held,) = _listed_outputs(state, project, f"analyze/{PRODUCER}")[f"analyze/{PRODUCER}"].outputs
    view = SuccessView(ImmutableArtifactBlobProvider(project / "results"))
    (recorded,) = view.read_receipt(view.authored_ref(
        _listed_outputs(state, project, f"analyze/{PRODUCER}")[f"analyze/{PRODUCER}"].request_id,
    )).products[held.role]
    assert (held.custody, held.size_bytes, held.read_by) == ("held", recorded.recorded.size, ["analyze"])

    reader_fails.clear()
    code, out, err = command(state, "run", project, "analyze", "--json")
    assert code == 0, err
    for item in StudioJobSubmission.model_validate_json(out).items:
        ended(inline_host, item.job_id)
    wait_until(lambda: _listed_outputs(state, project, f"analyze/{PRODUCER}")[f"analyze/{PRODUCER}"].outputs[0].custody == "not_kept")


def test_a_side_run_is_launched_listed_promoted_and_dismissed_from_the_command_line(inline_host, tmp_path, backend_at):
    from feedbax.contracts.side_run import StudioSideRunLaunched, StudioSideRunPromoted, StudioSideRuns
    from feedbax.host import HostClient
    from tests.support.host import ended

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=10), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def call(*args):
        code, out, err = command(state, *args)
        if "--json" not in args:
            return code, out, err
        return code, out, written_refusals(err)

    code, _, problems = call("run", declaration, "train", "--note", "alone", "--json")
    assert code == 2 and problems[0].code == "note_without_set"
    code, _, problems = call("run", declaration, "train", "--set", "training_config.no_such=1", "--json")
    assert code == 2 and (problems[0].code, problems[0].at.path) == ("side_run_path", "training_config.no_such")

    code, out, _ = call(
        "run", declaration, "train", "--set", "training_config.batch_size=2", "--until", "5", "--note", "small",
        "--json",
    )
    assert code == 0, out
    launched = StudioSideRunLaunched.model_validate_json(out)
    (item,) = launched.submission.items
    assert ended(inline_host, item.job_id)["checkpoint"]["completed_updates"] == 5
    code, out, _ = call("run", declaration, "train", "--set", "training_config.batch_size=3")
    *submitted, last = out.splitlines()
    assert code == 0 and last.startswith("side run ")
    other = last.split()[-1]
    ended(inline_host, next(line.split()[-1] for line in submitted if " admitted " in line))

    code, out, _ = call("side-run", "list", "train", "--project-dir", declaration, "--json")
    listed = StudioSideRuns.model_validate_json(out).side_runs
    assert {side.note for side in listed} == {"small", None}
    code, out, _ = call("side-run", "promote", launched.id[:8], "--project-dir", declaration, "--json")
    assert code == 0 and not StudioSideRunPromoted.model_validate_json(out).kept
    code, _, _ = call("side-run", "dismiss", other, "--project-dir", declaration)
    assert code == 0
    code, out, _ = call("side-run", "list", "--project-dir", declaration)
    assert (code, out) == (0, "")
    code, _, problems = call("side-run", "dismiss", other, "--project-dir", declaration, "--json")
    assert code == 2 and problems[0].code == "unknown_side_run"



def test_a_finished_job_is_dismissed_from_the_command_line(inline_host, tmp_path, backend_at):
    from feedbax.contracts.jobs import StudioActivityJob
    from feedbax.host import HostClient

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=10), name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def call(*args):
        code, out, err = command(state, *args)
        return code, out, written_refusals(err) if code else err

    code, out, _ = call("run", declaration, "train", "--json")
    assert code == 0
    (item,) = StudioJobSubmission.model_validate_json(out).items
    code, _, problems = call("jobs", "dismiss", item.job_id, "--project-dir", declaration, "--json")
    assert code == 2 and problems[0].code == "job_conflict"
    ended(inline_host, item.job_id)
    other = projects / "other" / "other.feedbax"
    save_project(other.parent, managed_train_project(batches=10), name="other")
    assert call("jobs", "dismiss", "--all", "--project-dir", other) == (0, "", "")
    code, out, _ = command(state, "jobs", "dismiss", "--all", cwd=tmp_path)
    assert code == 0 and f"{item.job_id}\tdismissed" in out.splitlines()
    assert call("jobs", "dismiss", "--all", "--project-dir", declaration) == (0, "", "")
    code, out, _ = call("jobs", "dismiss", item.job_id, "--project-dir", declaration, "--json")
    assert code == 0 and StudioActivityJob.model_validate_json(out).seen
    code, _, problems = call("jobs", "dismiss", "no-such-job", "--project-dir", declaration, "--json")
    assert (code, problems[0].code) == (2, "job_missing")


def test_a_run_whose_machine_opening_failed_is_dismissed_from_the_command_line(tmp_path, backend_at):
    from feedbax.bin.project_commands import CommandBackend
    from feedbax.orchestration.session_jobs import recorded_failed_openings
    from feedbax.web.services.remote_runs import ProjectRemoteRuns
    from tests.support.failed_openings import CountedOwner, FailedOpenings

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    save_project(declaration.parent, managed_train_project(batches=10), name="managed")
    state = backend_at(projects)
    at = CommandBackend(state, tmp_path, {})
    project = at.open_project(declaration)
    store = state.project_folders.read_authored_snapshot(project, revision=None).store_path
    (key,) = (row.key for row in at.compile_steps(declaration, ["train"]).plan.rows if row.key.step == "train")
    controller = FailedOpenings(tmp_path / "controller")
    controller.failed(project, store, key.row, variant=key.variant, step=key.step)
    state.remote_runs = ProjectRemoteRuns(CountedOwner((controller.driver.root,), controller.openings))

    assert command(state, "jobs", "dismiss", "--run", "train", "--project-dir", declaration)[:2] == (0, "train\tdismissed\n")
    assert recorded_failed_openings(controller.driver.root, project, store) == ()
    code, _, err = command(state, "jobs", "dismiss", "--run", "train", "--project-dir", declaration, "--json")
    assert (code, written_refusals(err)[0].code) == (2, "no_failed_opening")


def test_results_are_kept_stopped_recomputed_and_listed_from_the_command_line(
    inline_host, tmp_path, backend_at, monkeypatch,
):
    from feedbax.contracts.effective_success import Product, success_content_ref
    from feedbax.contracts.result_keeping import StudioMarkedNotKept, StudioResultKeepSaved, StudioResultRecomputed
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.retirement import retirement_records
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.host import ended
    from tests.support.held_outputs import PRODUCER, READER, _definition

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    projects = tmp_path / "projects"
    save_project(ProjectFolderService(projects, application_registries()).root / "held", Project.model_validate(_definition(False)))
    project = projects / "held"
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))

    def call(*args):
        code, out, err = command(state, *args, "--project-dir", project, "--json")
        return code, out, written_refusals(err)

    def settled(submission):
        return [ended(inline_host, item.job_id) for item in submission.items if item.disposition == "admitted"]

    code, out, _ = command(state, "run", project, "--json")
    assert code == 0, out
    assert {job["state"] for job in settled(StudioJobSubmission.model_validate_json(out))} == {"succeeded"}
    store = ImmutableArtifactBlobProvider(project / "results")

    code, out, _ = call("result", "list", "--marked-not-kept")
    assert code == 0 and StudioMarkedNotKept.model_validate_json(out).results == []
    code, out, _ = call("result", "stop-keeping", f"analyze/{READER}")
    saved = StudioResultKeepSaved.model_validate_json(out)
    assert code == 0 and saved.kept == [] and saved.removed == []
    code, out, _ = call("result", "list", "--marked-not-kept")
    (listed,) = StudioMarkedNotKept.model_validate_json(out).results
    assert listed.address == f"analyze/{READER}" and listed.size_bytes > 0
    assert saved.left is not None and (saved.left.count, saved.left.size_bytes) == (1, listed.size_bytes)

    code, out, _ = call("result", "recompute", PRODUCER)
    assert code == 0, out
    (submission,) = StudioResultRecomputed.model_validate_json(out).submissions
    (made,) = [job for job in settled(submission) if job["state"] == "succeeded"]
    code, out, _ = call("result", "recompute", PRODUCER)
    assert code == 0 and StudioResultRecomputed.model_validate_json(out).submissions == []

    code, out, _ = call("result", "keep", PRODUCER)
    assert code == 0 and StudioResultKeepSaved.model_validate_json(out).kept == [made["request"]]
    view = SuccessView(store)
    (product,) = [product for members in view.read_receipt(view.authored_ref(made["request"])).products.values() for product in members]
    assert isinstance(product, Product) and store.object_path(success_content_ref(product.content)).is_file()

    code, out, _ = call("result", "stop-keeping", f"analyze/{READER}", "--remove-kept")
    (removed,) = StudioResultKeepSaved.model_validate_json(out).removed
    assert code == 0 and (removed.count, removed.size_bytes) == (1, listed.size_bytes) and removed.record is not None
    (record,) = [record for name, record in retirement_records(store) if name == removed.record]
    assert record.command is not None and record.reason is None
    assert (record.command.command, record.command.subject, record.command.actor.client) == (
        "stopKeepingResult", f"/steps/analyze/{READER}", "cli",
    )
    code, out, _ = call("result", "list", "--marked-not-kept")
    assert code == 0 and StudioMarkedNotKept.model_validate_json(out).results == []

    code, _, problems = call("result", "keep", "no-such-node")
    assert code == 2 and problems[0].code == "unknown_address"


def test_a_side_run_of_a_project_with_variants_is_of_the_default_variants_row(inline_host, tmp_path, backend_at):
    """Catches `run <step> --set` refused as matching several rows when the step has a row in each variant."""
    from feedbax.contracts.side_run import StudioSideRunLaunched
    from feedbax.host import HostClient

    projects = tmp_path / "projects"
    declaration = projects / "managed" / "managed.feedbax"
    project = managed_train_project(batches=4).model_copy(update={"sweep": Sweep.model_validate({"rows": {
        "base": {}, "longer": {"patches": {"steps.train.base.inline.training_config.n_batches": {"value": 6}}},
    }})})
    save_project(declaration.parent, project, name="managed")
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    assert command(state, "status", declaration, "--json")[0] == 0
    code, out, err = command(state, "run", declaration, "train", "--set", "training_config.batch_size=2", "--json")
    assert code == 0, err
    launched = StudioSideRunLaunched.model_validate_json(out)
    assert launched.record.row == "default"
    assert [item.disposition for item in launched.submission.items] == ["admitted"]
