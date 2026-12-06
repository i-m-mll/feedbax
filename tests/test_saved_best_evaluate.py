"""Plans of Best rules: the ranked rows they make and the tasks each candidate keeps."""

from feedbax.contracts.project import Project
from feedbax.planner.project_plan import PlanRequests, compile_project
from feedbax.application.composition import load_application
from feedbax.planner.project_plan_io import dump_plan_requests, load_plan_requests
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import BestRank
from feedbax.contracts.rollout import RolloutParameters
from tests.test_saved_update_series import definition



def authored_best():
    raw = definition("last")
    path = "settings.optimizer.learning_rate.value"
    raw["steps"]["train"]["sweep"] = {"axes": {"rate": {"values": {
        name: {"value": value, "patches": {path: {"value": value}}}
        for name, value in (("a", 0.003), ("b", 0.002), ("c", 0.001))
    }}}}
    subject = raw["steps"]["baseline"]["inputs"]["subject"]
    subject["where"] = {"rule": "lowest 2 train_loss"}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    return raw


def test_best_plan_identity_changes_with_candidates_and_refuses_unsupported_rules():
    raw = authored_best()
    before = compile_project(Project.model_validate(raw))
    assert not before.diagnostics
    plan_requests = PlanRequests.from_plan(before)
    decoded, _ = load_plan_requests(dump_plan_requests(plan_requests, None), load_application().bundle)
    assert decoded == plan_requests
    leaf = raw["steps"]["train"]["sweep"]["axes"]["rate"]["values"]
    edit = "settings.optimizer.learning_rate.value"
    leaf["d"] = {"patches": {edit: {"value": .004}}}
    after = compile_project(Project.model_validate(raw))
    assert not after.diagnostics
    old = {row.key: row.request_id for row in before.runs}
    new = {row.key: row.request_id for row in after.runs}
    assert all((old[run.key] == new[run.key]) == (run.kind == "train") for run in before.runs)
    subject = raw["steps"]["baseline"]["inputs"]["subject"]
    subject["where"]["rule"] += " per missing"
    refused = compile_project(Project.model_validate(raw))
    assert [item.path for item in refused.diagnostics] == ["inputs.subject.where.rule"]
    subject["where"] = {"rule": "highest 1 missing_metric"}
    [refused] = compile_project(Project.model_validate(raw)).diagnostics
    assert refused.path == "inputs.subject.where.rule"


def test_best_preserves_each_producers_task_when_applying_the_same_keyed_edit():
    raw = authored_best()
    values = raw["steps"]["train"]["sweep"]["axes"]["rate"]["values"]
    for chance, item in zip((0.2, 0.4, 0.6), values.values(), strict=True):
        item["patches"]["trial_documents.task.variables.catch.value.args.0.value"] = {"value": chance}
    raw["steps"]["baseline"]["base"]["inline"]["params"]["variation"] = {
        "extend-cue": {"op": "replace", "path": "task.epochs.cue.end.max_steps", "value": 22},
    }

    plan = compile_project(Project.model_validate(raw))
    assert not plan.diagnostics, plan.diagnostics
    evaluated = [run for run in plan.runs if run.kind == "evaluate"]
    assert len(evaluated) == 2
    for run in evaluated:
        decoded = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
        parameters = RolloutParameters.model_validate(decoded.spec.params)
        rank = decoded.inputs["subject"][0].reference
        assert isinstance(rank, BestRank)
        assert set(parameters.best_variant_tasks) == {candidate.key for candidate in rank.candidates}
        chances = []
        for candidate in rank.candidates:
            replacement, = parameters.for_best_candidate(candidate.key).variation
            assert replacement.path == "task"
            cue = next(epoch for epoch in replacement.value["epochs"] if epoch["id"] == "cue")
            assert cue["end"]["max_steps"] == 22
            catch = next(variable for variable in replacement.value["variables"] if variable["id"] == "catch")
            chances.append(catch["value"]["args"][0]["value"])
        assert sorted(chances) == [0.2, 0.4, 0.6]
