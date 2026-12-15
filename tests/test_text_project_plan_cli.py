"""Compare the text CLI to a Plan compiled from the same Studio authoring."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import STUDIO_WRITE_LOCK_FILENAME
from feedbax.planner.project_plan import PlanRequest, PlanRequests, RunKey, compile_project, diff_plan_requests
from feedbax.planner.plan_requests import dump_plan_requests, load_plan_requests
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_specs import EvaluationRequestSpec
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.commands import command
from tests.support.documents import editing
from tests.support.model_documents import read_changed_model
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project
from tests.support.project_analyze_plan import _operations
from tests.support.text_project_plan_cli import _edit, _files, write_walkthrough
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries
from tests.support.project_files import changing


@pytest.fixture
def plan(tmp_path, backend_at):
    """Run ``feedbax plan`` in one backend over the test's folder: its exit code, stdout and stderr."""
    state = backend_at(tmp_path)
    return lambda *argv, cwd=None: command(state, "plan", *argv, cwd=cwd)


def test_cli_review_keeps_managed_source_addresses(tmp_path, plan):
    root = tmp_path / "mixed"
    base = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    model = base["documents"]["point-mass"]["payload"]
    model["interior"]["components"]["plant"]["fields"]["mass"] = 1.25
    steps = base["steps"]
    train = steps["train"]
    train["label"] = "Source training"
    train["base"]["inline"]["seed"] = 0
    train["base"]["inline"]["settings"]["grad_clip"] = 1.0
    train["sweep"] = {
        "axes": {"seed": {"label": "Seed choice", "values": {
            tag: {"label": f"Seed {value}", "patches": {"seed": {"value": value}}}
            for tag, value in (("a", 1), ("b", 2))
        }}},
        "exceptions": {"restore": {
            "where": {"rows": ["seed=a"]},
            "patches": {"settings.grad_clip": {"value": 0.5}},
        }},
    }
    steps["child"] = {"label": "Child", "kind": "train", "base": {"step": "train"}}
    steps["evaluate"] = managed_evaluation_step("child")
    steps["evaluate"]["inputs"]["subject"]["where"] = {
        "clauses": [{"seed": [{"id": "a", "label": "a"}]}],
    }
    variant_path = "steps.train.base.inline.training_config.batch_size"
    base["sweep"] = {"rows": {"control": {}, "variant": {"label": "Larger batch", "patches": {
        variant_path: {"value": 8},
    }}}}

    def save(raw):
        save_project(root, Project.model_validate(raw), name="mixed")

    def source(kind, key, path, name, **coordinates):
        return {"kind": kind, "key": key, "path": path, "name": name, **coordinates}

    mass = ("documents", "point-mass", "payload", "interior", "components", "plant", "fields", "mass")
    batch_size = ("steps", "train", "base", "inline", "training_config", "batch_size")
    swept = ("steps", "train", "sweep", "axes", "seed", "values", "b", "patches", "seed", "value")
    exception = ("steps", "train", "sweep", "exceptions", "restore", "patches", "settings.grad_clip", "value")
    variant = ("sweep", "rows", "variant", "patches", variant_path, "value")
    subject = ("steps", "evaluate", "inputs", "subject", "where", "clauses", 0, "seed")
    model_source = source("document", "point-mass", "/interior/components/plant/fields/mass", base["documents"]["point-mass"]["label"])
    step_source = source("step", "train", "/base/inline/training_config/batch_size", "Source training", step="train")
    sweep_source = source(
        "sweep_value", "b", "/sweep/axes/seed/values/b/patches/seed/value", "Seed 2",
        step="train", axis="seed", value="b", axis_name="Seed choice",
    )
    exception_source = source("exception", "restore", "/sweep/exceptions/restore/patches/settings.grad_clip/value", "Exception", step="train")
    variant_source = source("variant", "variant", "/steps/train/base/inline/training_config/batch_size", "Larger batch", variant="variant")
    def upstream(row):
        return source("upstream", "child", "", "Child", step="child", variant="control", row=row)

    cases = (
        (mass, 3, RunKey("control", "child", "seed=a"), model_source, model_source),
        (batch_size, 6, RunKey("control", "child", "seed=a"), step_source, step_source),
        (swept, 7, RunKey("control", "child", "seed=b"), sweep_source, sweep_source),
        (exception, 2.0, RunKey("control", "child", "seed=a"), exception_source, exception_source),
        (variant, 12, RunKey("variant", "child", "seed=a"), variant_source, variant_source),
        (subject, [{"id": "b", "label": "b"}], RunKey("control", "evaluate", "default"), upstream("seed=a"), upstream("seed=b")),
    )
    save(base)
    baseline = tmp_path / "baseline.json"
    assert plan(root, "--out", baseline)[0] == 0
    archived, scope = load_plan_requests(baseline.read_bytes(), application_registries())
    assert dump_plan_requests(archived, scope) == baseline.read_bytes()
    assert replace(archived, source_index=None) == PlanRequests.from_plan(compile_project(
        Project.model_validate(base), application_registries(),
    ))
    for path, value, key, before, after in cases:
        edited = deepcopy(base)
        target = edited
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value
        if path == batch_size:
            edited["steps"]["train"]["label"] = "Revised training"
            after = after | {"name": "Revised training"}
        save(edited)
        code, out, err = plan(root, "--check", baseline, "--json")
        assert code == 1, err
        rows = json.loads(out)["review"]
        row = next(row for row in rows if row["key"] == {"variant": key.variant, "step": key.step, "row": key.row})
        assert row["state"] == "changed"
        assert (row["before_source"], row["after_source"]) == (before, after)
    assert not (root / "results").exists()


def test_saved_source_snapshot_does_not_follow_project_mutations():
    project = managed_train_project()
    original = PlanRequests.from_plan(compile_project(project, application_registries(), capture_sources=True))
    original_bytes = dump_plan_requests(original, None)
    with editing(project, "point-mass") as model:
        model["step_seconds"] = "20 ms"
    assert dump_plan_requests(original, None) == original_bytes


def test_cli_review_locates_derived_trials_and_addressed_model_field(tmp_path, plan):
    from feedbax.contracts.model_address import ModelAddress
    from feedbax.contracts.task_document import StoredTaskDocument

    root = tmp_path / "derived"
    project = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    first, second, *_ = StoredTaskDocument.model_validate(
        project["documents"]["simple-reaches-task"]["payload"]
    ).lower().condition_ids
    evaluate = managed_evaluation_step("train")
    params = evaluate["base"]["inline"]["params"]
    params["trial_set"] = {"kind": "conditions", "ids": [first, second]}
    project["steps"]["evaluate"] = evaluate
    field = ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    })
    edit = {"op": "set_field", "address": field.model_dump(mode="json"), "value": 2.0}
    shared = project["steps"]["train"]["base"]["inline"]["trial_documents"]["model"]["document"]
    changed = read_changed_model(project, "train", [edit])

    def save():
        save_project(root, Project.model_validate(project), name="derived")

    save()
    baseline = tmp_path / "baseline.json"
    assert plan(root, "--out", baseline)[0] == 0
    params["trial_set"]["ids"] = [second, first]
    edit["value"] = 3.0
    read_changed_model(project, "train", [edit], base=shared, name=changed)
    save()
    code, out, err = plan(root, "--check", baseline, "--json")
    assert code == 1, err
    review = {item["key"]["step"]: item for item in json.loads(out)["review"]}
    train = review["train"]
    assert train["path"].endswith(".plant.fields.mass")
    assert train["before_source"] == train["after_source"] == {
        "kind": "document", "key": changed, "path": "/interior/components/plant/fields/mass",
        "name": project["documents"][changed]["label"],
    }
    evaluation = review["evaluate"]
    assert evaluation["path"] == "payload.params.trial_set.ids.0"
    assert evaluation["before_source"] == evaluation["after_source"] == {
        "kind": "step", "key": "evaluate", "step": "evaluate", "path": "/base/inline/params/trial_set/ids/0",
        "name": evaluate["label"],
    }


def test_cli_review_uses_saved_pinned_source_without_reopening_it(tmp_path, plan):
    root = tmp_path / "reaching"
    project, files = write_walkthrough(root)
    shared = tmp_path / "shared-figure.json"
    raw = json.dumps({"payload": project.documents["velocity-figure"].payload}, indent=2).encode()
    shared.write_bytes(raw)

    def pin(document):
        document.clear()
        document.update(path="../shared-figure.json", sha256=sha256_bytes(raw), pointer="/payload")

    _edit(root, files, "velocity-figure", pin)
    baseline = tmp_path / "baseline.json"
    assert plan(root, "--out", baseline)[0] == 0
    shared.unlink()

    def inline(document):
        document.clear()
        document.update(project.documents["velocity-figure"].payload, theme="plotly_dark")

    _edit(root, files, "velocity-figure", inline)
    code, out, err = plan(root, "--check", baseline, "--json")
    assert code == 1, err
    reviews = json.loads(out)["review"]
    review = next(item for item in reviews if item.get("element") == "profile")
    assert review["before_source"] == {
        "kind": "document", "key": "../shared-figure.json", "path": "/payload/theme",
        "name": "../shared-figure.json",
    }
    assert review["after_source"] == {
        "kind": "document", "key": "velocity-figure", "path": "/theme",
        "name": project.documents["velocity-figure"].label,
    }
    truncated = json.loads(baseline.read_bytes())
    truncated["sources"]["externals"].clear()
    baseline.write_text(json.dumps(truncated))
    code, out, err = plan(root, "--check", baseline)
    assert code == 2, err
    assert str(baseline) in err


def test_cli_review_matches_studio_authoring_and_detects_report_drift(
    tmp_path, plan
):
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    code, out, err = plan("--out", "plan.json", cwd=root)
    assert code == 0, err
    assert {line.split()[1].split(":")[0] for line in out.splitlines()} == {
        "train",
        "evaluate",
        "analyze",
        "render",
        "report",
    }
    saved = root / "plan.json"
    files["plan.json"] = saved.read_bytes()
    assert _files(root) == files | {STUDIO_WRITE_LOCK_FILENAME: b""}
    review, scope = load_plan_requests(files["plan.json"], application_registries())
    folders = ProjectFolderService(tmp_path, application_registries(operations=_operations()))
    api = folders.read_plan(root.name, revision=None).plan
    assert not api.diagnostics and scope is None
    assert replace(review, source_index=None) == PlanRequests.from_plan(api)
    files[STUDIO_WRITE_LOCK_FILENAME] = b""
    assert _files(root) == files | {STUDIO_WRITE_LOCK_FILENAME: b""}
    assert not (root / "results").exists()

    code, out, err = plan("--check", "../plan.json", cwd=root / "steps")
    assert code == 0, err
    lines = out.splitlines()
    assert len(lines) == len(review.entries)
    assert all(line.split()[1] == "unchanged" for line in lines)
    _edit(
        root,
        files,
        "velocity-report",
        lambda document: document["blocks"][0].update(markdown="Edited interpretation."),
    )
    code, out, err = plan("--check", "../plan.json", cwd=root / "steps")
    assert code == 1, err
    changes = [
        line for line in out.splitlines() if line.split()[1] != "unchanged"
    ]
    (change,) = changes
    assert change.startswith("report changed(payload.blocks.0.markdown) report:")
    assert "before=document:velocity-report/blocks/0/markdown" in change
    assert _files(root) == files | {STUDIO_WRITE_LOCK_FILENAME: b""}
    assert not (root / "results").exists()


def test_saved_plan_keeps_figure_edges_and_reports_removed_requests(tmp_path, plan):
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    baseline = tmp_path / "plan.json"
    assert plan(root / "steps", "--variant", "default", "--out", baseline)[0] == 0
    initial = baseline.read_bytes()
    _, scope = load_plan_requests(initial, application_registries())
    assert scope == ("default",)
    _edit(root, files, "velocity-figure", lambda document: document.update(theme="plotly_dark"))
    code, out, err = plan(root, "--check", baseline)
    assert code == 1, err
    lines = out.splitlines()
    assert any(
        "analyze/profile changed(payload.views.profile.figure.theme)" in line
        for line in lines
    )
    assert any(
        line.startswith("report changed(inputs.velocity_summary)")
        and line.endswith("upstream=analyze/profile")
        for line in lines
    )

    (root / "steps/report.json").unlink()
    del files["steps/report.json"]
    code, out, err = plan(root / "steps", "--variant", "default", "--check", baseline)
    assert code == 1, err
    assert "report removed report:" in out
    assert baseline.read_bytes() == initial
    assert _files(root) == files | {STUDIO_WRITE_LOCK_FILENAME: b""}
    assert not (root / "results").exists()


def test_cli_refuses_writes_to_the_project_inputs_or_store(tmp_path, plan):
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    for path in (
        root / "other.feedbax",
        root / "steps/plan.json",
        root / "results/plan.json",
    ):
        code, out, err = plan(root, "--out", path)
        assert code == 2, err
        assert "review file" in err
    assert _files(root) == files | {STUDIO_WRITE_LOCK_FILENAME: b""}
    assert not (root / "results").exists()


def test_cli_locates_the_exact_declaration_and_stops_at_ambiguity(tmp_path, plan):
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    declaration, = (root / name for name in files if name.endswith(".feedbax"))
    child = root / "working"
    child.mkdir()
    code, out, err = plan(cwd=child)
    assert code == 0, err
    expected = out
    for selection in (root, declaration):
        code, out, err = plan(selection)
        assert code == 0, err
        assert out == expected
    code, out, err = plan(root / "missing.feedbax")
    assert code == 2, err
    assert "not the folder's project declaration" in err
    for name in ("one.feedbax", "two.feedbax"):
        (child / name).write_bytes(declaration.read_bytes())
    code, out, err = plan(cwd=child)
    assert code == 2, err
    assert "one.feedbax, two.feedbax" in err
    (child / "two.feedbax").unlink()
    (child / "one.feedbax").rename(child / "bad name.feedbax")
    code, out, err = plan(cwd=child)
    assert code == 2, err
    assert "invalid project name" in err
    declaration.unlink()
    code, out, err = plan(root)
    assert code == 2, err
    assert "no *.feedbax" in err


def test_a_plan_of_named_steps_reports_only_them_and_the_steps_they_read(tmp_path, plan):
    """Caught: a Problem of another step, compiled earlier in the backend, failing a plan that does not name it."""
    root = tmp_path / "reaching"
    _, files = write_walkthrough(root)
    _edit(root, files, "velocity-analysis", lambda document: document["operations"]["align"].update(operation="feedbax.unknown"))
    code, _, err = plan(root)
    assert code == 2 and "feedbax.unknown" in err
    code, out, err = plan(root, "baseline")
    assert code == 0 and "feedbax.unknown" not in err, err
    assert [line.split()[0] for line in out.splitlines()] == ["baseline"]
    code, out, err = plan(root, "baseline", "--json")
    assert code == 0 and not err, err
    assert {step["step_id"] for step in json.loads(out)["window_map"]["steps"]} == {"train", "baseline"}
    code, _, err = plan(root, "report")
    assert code == 2 and "feedbax.unknown" in err


def test_cli_and_managed_plan_share_a_project_relative_figure_pin(tmp_path, plan):
    root = tmp_path / "reaching"
    project, files = write_walkthrough(root)
    baseline = tmp_path / "plan.json"
    assert plan(root, "--out", baseline)[0] == 0
    shared = tmp_path / "shared-figure.json"
    raw = json.dumps({"payload": project.documents["velocity-figure"].payload}).encode()
    shared.write_bytes(raw)
    digest = sha256_bytes(raw)

    def pin(document):
        document.clear()
        document.update(path="../shared-figure.json", sha256=digest, pointer="/payload")

    _edit(root, files, "velocity-figure", pin)
    code, out, err = plan(root / "steps", "--check", baseline)
    assert code == 0, err
    assert "analyze/profile unchanged render:" in out
    code, out, err = plan(root, "--out", shared)
    assert code == 2, err
    assert "review file overlaps an authored project file" in err
    assert shared.read_bytes() == raw
    review, _ = load_plan_requests(baseline.read_bytes(), application_registries())
    folders = ProjectFolderService(tmp_path, application_registries(operations=_operations()))
    settled = folders.read_plan("reaching", revision=None)
    assert not settled.plan.diagnostics
    assert PlanRequests.from_plan(settled.plan) == replace(review, source_index=None)

    with changing(shared):
        shared.write_bytes(b"{")
    code, out, err = plan(root, "--check", baseline)
    assert code == 2, err
    assert "analyze/align unchanged analyze:" in out
    assert "analysis/profile/profile//figure/sha256:payload.sha256 steps/analyze.json" in err
    assert f": expected {digest}, got {sha256_bytes(b'{')}" in err
    refused = folders.read_plan("reaching", revision=settled.revision)
    problem = next(problem for problem in refused.plan.diagnostics if problem.element == "profile")
    assert (problem.document, problem.document_path) == ("velocity-figure", "payload.sha256")
    assert any(key.name == "align" for key in refused.plan.elements)
    assert not any(key.name == "profile" for key in refused.plan.elements)
    assert not any(run.kind == "report" for run in refused.plan.runs)
    assert {name: data for name, data in _files(root).items() if name != STUDIO_WRITE_LOCK_FILENAME} == files


def test_portable_review_factors_nested_fields_and_keeps_null_and_arrays():
    first = encode_request(EvaluationRequestSpec(
        evaluation_type="rollout", params={"nested": {"shared": [None, True], "choice": None}},
    ), {})
    second = encode_request(EvaluationRequestSpec(
        evaluation_type="rollout", params={"nested": {"shared": [None, True], "choice": [1, None]}},
    ), {})
    key = RunKey("default", "evaluate", "default")
    sibling = RunKey("default", "evaluate", "sibling")
    original = PlanRequests(
        {current: PlanRequest(current, item.id, {}) for current, item in ((key, first), (sibling, second))},
        {item.id: item.data for item in (first, second)},
        {},
    )
    encoded = dump_plan_requests(original, ("default",))
    data = json.loads(encoded)
    group, = data["request_groups"]
    assert data["schema_version"] == "feedbax.project-plan.v2"
    assert group["common"]["spec"]["params"]["nested"] == {"shared": [None, True]}
    assert group["requests"][first.id]["spec"]["params"]["nested"] == {"choice": None}
    restored, scope = load_plan_requests(encoded, application_registries())
    assert restored == original
    assert scope == ("default",)
    assert list(restored.entries) == list(original.entries)
    assert dump_plan_requests(restored, scope) == encoded
    updated = PlanRequests({key: PlanRequest(key, second.id, {})}, {second.id: second.data}, {})
    assert diff_plan_requests(restored, updated) == diff_plan_requests(original, updated)

    shared_override = deepcopy(data)
    residual = shared_override["request_groups"][0]["requests"][first.id]
    residual["spec"]["params"]["nested"]["shared"] = [None, True]
    with pytest.raises(ValueError, match="repeats shared field"):
        load_plan_requests(json.dumps(shared_override).encode(), application_registries())

    changed_identity = deepcopy(data)
    residual = changed_identity["request_groups"][0]["requests"][first.id]
    residual["spec"]["params"]["nested"]["choice"] = False
    with pytest.raises(ValueError, match="does not match"):
        load_plan_requests(json.dumps(changed_identity).encode(), application_registries())

    old = {"schema_version": "feedbax.project-plan.v1", "entries": [], "requests": {}, "documents": {}}
    with pytest.raises(ValueError, match="schema_version"):
        load_plan_requests(json.dumps(old).encode(), application_registries())


@pytest.mark.parametrize(("before", "after"), (
    ({"a.b/x": None}, {}),
    ({"a.b/x": True}, {"a.b/x": 1}),
    ({}, {"a.b/x": {"nested": 1}}),
))
def test_review_attributes_opaque_parameter_edits(before, after):
    key = RunKey("default", "evaluate", "default")
    authored = managed_train_project()

    def review(params):
        project = Project.model_validate({
            "steps": {
                "train": authored.steps["train"],
                "evaluate": {
                    "label": "Evaluate",
                    "kind": "evaluate",
                    "base": {"inline": {"evaluation_type": "custom", "params": params}},
                    "inputs": {"subject": {"step": "train", "checkpoint": "last"}},
                },
            },
            "documents": authored.documents,
        })
        plan = compile_project(project, application_registries(), capture_sources=True)
        assert not plan.diagnostics
        return load_plan_requests(dump_plan_requests(PlanRequests.from_plan(plan), None), application_registries())[0]

    result = diff_plan_requests(review(before), review(after))[key]
    assert result.path == "payload.params.a.b/x"
    for params, source in ((before, result.before_source), (after, result.after_source)):
        assert (source.path if source is not None else None) == (
            "/base/inline/params/a.b~1x" if params else None
        )


def test_plan_writes_each_problem_that_keeps_a_row_from_running(tmp_path, plan):
    """One Train row's Model does not pair with its Task and the other's Objective has no enabled terms; both rows
    are planned, and each Problem is written once, on its row, at its path."""
    from tests.support.blocked_inputs import one_bad_train_row

    raw = one_bad_train_row()
    del raw["steps"]["baseline"]
    for term in raw["documents"]["objective"]["payload"]["terms"].values():
        term["enabled"] = False
    root = tmp_path / "refused"
    save_project(root, Project.model_validate(raw), name="refused")
    code, out, err = plan(root)
    assert code == 0, err
    assert len(out.splitlines()) == 2
    lines = [line for line in err.splitlines() if not line.startswith("feedbax plan: Compiling")]
    runs = [line.split(" [")[0] for line in lines]
    assert runs.count("train@rate=high") == 1 and runs.count("train@rate=low") >= 1, lines
    (terms,) = [line for line in lines if line.startswith("train@rate=high ")]
    assert terms == (
        "train@rate=high [default] /trial_documents/objective/terms objective/objective:/terms steps/train.json: "
        "Objective has no enabled terms."
    )
    assert all(
        " /trial_documents/model/" in line and ' model/reach-model/{"composites":[],' in line
        for line in lines if line.startswith("train@rate=low ")
    ), lines
