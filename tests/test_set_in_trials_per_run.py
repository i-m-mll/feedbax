"""A Set used in trials is checked per run against the Model that run uses, so one Evaluate takes subjects on different
Models ([issue:4beddb0]). Each test is one row of the case table in [issue:dad0e56] comment 9030b580, question 5.

The project: `reach-model`, and `based-model`, which is `reach-model` with a gain on its output wire; a Train of each;
`bank`, a Set whose entry adds a pulse to that wire, which fits both; `tuned`, a Set whose entry changes the gain,
which only `based-model` has."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.compile_projects import set_entries
from tests.support.saved_project import save_project

PROJECT = "per-run"
BASE = f"/api/projects/{PROJECT}"
WINDOW = {"spans": [{
    "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": "2 st"}, "end": {"offset": "2 st"},
}]}
GAIN = "/interior/wires/out/attachments/gain"
"""Where `based-model` has the gain that `tuned` changes."""


def _scale(factor: float, *, window: bool) -> dict:
    return {
        "kind": "intervention", "operation": "scale", **({"window": WINDOW} if window else {}),
        "operands": {"factor": {"kind": "value", "value": factor}},
    }


def _set(label: str, entries: dict) -> dict:
    return {"label": label, "schema": "feedbax.set_document.v2", "payload": {"entries": entries}}


def _raw(*subjects: str, use: str = "bank") -> dict:
    """The project, with `baseline`, an Evaluate of the Trains ``subjects`` over their runs that uses the Set ``use``
    in its trials."""
    raw = set_entries(1, 1).model_dump(mode="json", by_alias=True, exclude_unset=True)
    documents, steps = raw["documents"], raw["steps"]
    documents["based-model"] = {
        "label": "Based model", "schema": documents["reach-model"]["schema"], "base": {"document": "reach-model"},
        "differences": {GAIN: {"value": _scale(1, window=False)}},
    }
    documents["bank"] = _set("Bank", {"pulse": {"label": "Pulse", "differences": {
        "/interior/wires/out/attachments/pulse": {"value": _scale(2, window=True)},
    }}})
    documents["tuned"] = _set("Tuned", {"tuned": {"label": "Tuned", "differences": {
        f"{GAIN}/operands/factor/value": {"value": 3},
    }}})
    documents["tuned-family"] = _set("Tuned family", {"tuned": {
        "label": "Tuned", "over": {"k": {"low": 2, "high": 3}},
        "differences": {f"{GAIN}/operands/factor/value": {"value": 3}},
    }})
    documents["unchanged"] = _set("Unchanged", {"first": {"label": "First"}, "second": {"label": "Second"}})
    steps["train_again"] = deepcopy(steps["train"])
    steps["train_based"] = deepcopy(steps["train"])
    steps["train_based"]["base"]["inline"]["trial_documents"]["model"] = {"document": "based-model"}
    evaluate = steps["baseline"]
    evaluate["inputs"]["subject"] = [{"step": subject, "checkpoint": "last"} for subject in subjects]
    evaluate["sweep"] = {"axes": {"model": {"input": "subject"}, "seed": {"path": "params.seed", "values": [0, 1]}}}
    evaluate["set_fields"] = {"used": {"axis": {"set": use}, "sampling": {"kind": "weighted", "none": 0}}}
    return raw


def _plan(tmp_path, raw: dict):
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    return folders.read_plan(PROJECT, revision=None).plan


def _problems(plan) -> dict[tuple[str, str], set[str]]:
    """The Problems of `baseline`'s runs as the Problems list shows them, one per place and text, each with the
    subjects of the runs it is on; the step's own Problems under the subject ``""``."""
    found: dict[tuple[str, str], set[str]] = {}
    for row in plan.rows:
        if row.key.step == "baseline":
            subject = row.key.row.split("--")[0]
            for problem in row.problems:
                found.setdefault((problem.refusal.at.path or "", problem.refusal.text()), set()).add(subject)
    for problem in plan.diagnostics:
        if problem.step == "baseline":
            found.setdefault((problem.path, problem.detail), set()).add("")
    return found


def _planned(plan) -> dict[str, set[str]]:
    """The Train steps read by `baseline`'s runs that plan, by subject value."""
    found: dict[str, set[str]] = {}
    for run in plan.runs:
        if run.key.step == "baseline":
            producer = run.inputs["subject"].producer
            found.setdefault(run.key.row.split("--")[0], set()).add(producer.step if producer is not None else "")
    return found


def test_one_model_a_misfit_is_one_problem_on_the_step(tmp_path):
    """Every subject reads one Model, and the Set's entry changes a part it lacks: one Problem, naming the Set's
    entry and the path, however many runs and subjects the step has."""
    (problem, subjects), = _problems(_plan(tmp_path, _raw("train", "train_again", use="tuned"))).items()
    path, text = problem
    assert path == "/set_fields/used/entries/tuned"
    assert "/interior/wires/out/attachments/gain" in text and text.startswith("Reach model:")
    assert len(subjects) == 2


def test_different_models_a_set_that_fits_each_plans_every_run(tmp_path):
    """The subjects read a Model and a document based on it, and the Set fits each: every run plans, on its own
    subject's Model."""
    plan = _plan(tmp_path, _raw("train", "train_based"))
    assert _problems(plan) == {}
    runs = [row for row in plan.runs if row.key.step == "baseline"]
    assert len(runs) == 4 and len({run.request_id for run in runs}) == 4


def test_different_models_a_misfit_refuses_only_the_runs_of_that_model(tmp_path):
    """The Set's entry changes a part only the based Model has: one Problem, naming the other Model, the Set's entry
    and the path, on its subject's runs only; the based subject's runs plan."""
    plan = _plan(tmp_path, _raw("train", "train_based", use="tuned"))
    (problem, on), = _problems(plan).items()
    assert problem[0] == "/set_fields/used/entries/tuned" and problem[1].startswith("Reach model:")
    (planned, steps), = _planned(plan).items()
    assert steps == {"train_based"} and len(on) == 1 and planned not in on
    assert len([run for run in plan.runs if run.key.step == "baseline"]) == 2


def test_different_models_a_misfit_in_both_is_one_problem_per_model(tmp_path):
    """The Set misfits both Models: one Problem for each, each naming its Model."""
    raw = _raw("train", "train_based", use="misfit")
    raw["documents"]["misfit"] = _set("Misfit", {"absent": {"label": "Absent", "differences": {
        "/interior/wires/absent/attachments/pulse": {"value": _scale(2, window=True)},
    }}})
    problems = _problems(_plan(tmp_path, raw))
    assert sorted(text.split(":")[0] for _, text in problems) == ["Based model", "Reach model"]
    assert all(len(subjects) == 1 for subjects in problems.values())


def test_an_entry_that_changes_no_model_cannot_misfit(tmp_path):
    """Entries that change no Model are not checked against one: the step plans on both Models."""
    plan = _plan(tmp_path, _raw("train", "train_based", use="unchanged"))
    assert _problems(plan) == {}


def test_a_family_member_is_checked_as_an_entry_and_named(tmp_path):
    """A family whose members change a part only the based Model has: the Problem is on the family's entry, names a
    member, and the based subject's runs plan."""
    plan = _plan(tmp_path, _raw("train", "train_based", use="tuned-family"))
    (problem, on), = _problems(plan).items()
    assert problem[0] == "/set_fields/used/entries/tuned" and "tuned-low" in problem[1]
    (planned, steps), = _planned(plan).items()
    assert steps == {"train_based"} and planned not in on


def test_a_train_swept_over_a_model_field_is_checked_as_each_run_trained_it(tmp_path):
    """The subject Train is swept over the factor of its Model's gain, which `tuned` changes: every run plans, each
    on the Model as its Train run trained it."""
    raw = _raw("train_based", use="tuned")
    raw["steps"]["train_based"]["sweep"] = {"axes": {"factor": {
        "path": "{wire.out#gain.operands.factor.value}", "values": [1, 2],
    }}}
    plan = _plan(tmp_path, raw)
    assert _problems(plan) == {}
    runs = [run for run in plan.runs if run.key.step == "baseline"]
    assert len(runs) == 4 and len({run.inputs["subject"].producer for run in runs}) == 2


def test_subjects_that_are_model_documents_are_checked_per_document(tmp_path):
    """The subjects are the two Model documents, not Trains: the same, per document."""
    raw = _raw("train", use="tuned")
    evaluate = raw["steps"]["baseline"]
    evaluate["inputs"] = {
        "subject": [{"kind": "initial_model", "source": {"document": name}} for name in ("reach-model", "based-model")],
        "task": {"kind": "task", "source": {"document": "task"}},
        "objective": {"kind": "objective", "source": {"document": "objective"}},
    }
    plan = _plan(tmp_path, raw)
    (problem, on), = _problems(plan).items()
    assert problem[1].startswith("Reach model:")
    rows = {row.key.row.split("--")[0] for row in plan.rows if row.key.step == "baseline"}
    assert len(rows) == 2 and len(on) == 1
    assert len([run for run in plan.runs if run.key.step == "baseline"]) == 2


def test_a_set_across_runs_on_subjects_of_different_models_is_refused(tmp_path):
    """Unchanged: a Set across runs is generated from one Model document, so the step is refused once."""
    raw = _raw("train", "train_based")
    evaluate = raw["steps"]["baseline"]
    del evaluate["set_fields"]
    evaluate["sweep"]["axes"]["bank"] = {"set": "bank"}
    problems = _problems(_plan(tmp_path, raw))
    assert list(problems) == [("sweep.axes.bank.set", "The members of its subject read different Models.")]


@pytest.fixture
def studio(tmp_path):
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(_raw("train", "train_based")))
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        yield folders, client


def _post(folders, client, operation: str, body: dict):
    return client.post(f"{BASE}/op/{operation}", json={"revision": folders.read(PROJECT).revision} | body)


def test_studio_offers_the_sets_that_fit_every_model(studio):
    """A Set is offered when it fits every Model the step's subjects read: `bank` fits both, `tuned` only one."""
    folders, client = studio
    reply = _post(folders, client, "readSetsOffered", {"step": "baseline"})
    assert reply.status_code == 200, reply.text
    assert "bank" in reply.json()["sets"] and "tuned" not in reply.json()["sets"]


def test_the_set_view_is_shown_once_per_model(studio):
    """The Set's view on a step of two Models is drawn on each, named; on a step of one, once and unnamed."""
    folders, client = studio
    reply = _post(folders, client, "readSetView", {"step": "baseline", "set": "tuned"})
    assert reply.status_code == 200, reply.text
    models = reply.json()["models"]
    assert sorted(model["label"] for model in models) == ["Based model", "Reach model"]
    assert {model["document"]: model["label"] for model in models} == {"based-model": "Based model", "reach-model": "Reach model"}
    problems = {model["label"]: model["entries"][0]["problems"] for model in models}
    assert problems["Based model"] == [] and problems["Reach model"]
    single = _post(folders, client, "readSetView", {"step": "train_based", "set": "tuned"}).json()["models"]
    assert [model["label"] for model in single] == [None] and single[0]["entries"][0]["problems"] == []


@pytest.mark.parametrize("kind", ["save_set", "inline_set"])
def test_save_set_and_inline_set_are_refused_on_a_step_of_different_models(studio, kind):
    """Unchanged: they write a Set against one Model, so a step whose subjects read different Models refuses them."""
    folders, client = studio
    project = folders.read(PROJECT).project.model_dump(mode="json", by_alias=True, exclude_unset=True)
    axis = {"set": "bank"} if kind == "inline_set" else {"values": {"heavy": {"patches": {}}}}
    project["steps"]["baseline"]["sweep"]["axes"]["run"] = axis
    save_project(folders.root / PROJECT, Project.model_validate(project))
    reply = _post(folders, client, "prepareSetEdit", {"command": {"kind": kind, "step": "baseline", "axis": "run"}})
    assert reply.status_code == 422 and "read different Models" in reply.text, reply.text
