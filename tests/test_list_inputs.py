"""Gather list inputs from several steps and stack their runs by label."""

from copy import deepcopy

from feedbax.contracts.project import Project
from feedbax.planner.project_plan import PlannedAnalyzeRun, compile_project
from feedbax.contracts.request_identity import decode_request
from tests.test_project_analyze_plan import _operations
from tests.test_saved_light_run import _saved_light_definition


def _two_model_definition(masses=None):
    """Two Evaluate steps over a mass axis, each taking the Train step and one chosen row of a second.

    ``masses`` renames and revalues the second Evaluate's masses, so that no two Evaluate rows are one request.
    """
    definition = _saved_light_definition(paired=True)
    steps = definition["steps"]
    del steps["baseline"]
    steps["train_b"] = deepcopy(steps["train"]) | {"sweep": {"axes": {"rate": {
        "values": {
            key: {"value": rate, "patches": {"settings.optimizer.learning_rate.value": {"value": rate}}}
            for key, rate in (("low", 0.001), ("high", 0.003))
        },
    }}}}
    conditions = steps["conditions"]
    conditions["inputs"]["subject"] = [
        {"step": "train", "checkpoint": "last"},
        {"step": "train_b", "checkpoint": "last", "where": {"clauses": [{"rate": [{"id": "high", "label": "0.003"}]}]}},
    ]
    conditions["sweep"]["axes"] = {"model": {"input": "subject"}, **conditions["sweep"]["axes"]}
    steps["conditions_b"] = deepcopy(conditions)
    values = steps["conditions_b"]["sweep"]["axes"]["mass"]["values"]
    for old, (new, mass) in (masses or {}).items():
        value = values.pop(old)
        value["value"] = mass
        for patch in value["patches"].values():
            patch["value"] = mass
        values[new] = value
    steps["analyze"]["inputs"]["states"] = [{"step": "conditions"}, {"step": "conditions_b"}]
    bounds = definition["documents"]["velocity-figure"]["payload"]["layers"]["bounds"]
    bounds["group"] = ["member"]
    bounds["style"] = {"label": "{member}"}
    return definition


def test_zip_pairs_two_inputs_by_label_and_refuses_a_partial_pairing():
    definition = _two_model_definition()
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["inputs"] = {"left": {"kind": "dataset"}, "right": {"kind": "dataset"}}
    analysis["operations"]["align"]["inputs"]["states"] = {"input": "left"}
    del analysis["views"]
    reordered = [{"id": value, "label": value} for value in ("heavy", "nominal")]
    analyze = definition["steps"]["analyze"]
    analyze["inputs"] = {"left": {"step": "conditions"}, "right": {"step": "conditions_b", "where": {"clauses": [{"mass": reordered}]}}}
    analyze["sweep"] = {"axes": {"a": {"input": "left"}, "b": {"input": "right"}}, "combination": "zip"}
    del definition["steps"]["report"]
    plan = compile_project(Project.model_validate(definition), operations=_operations())
    assert not plan.diagnostics
    pairs = [run for run in plan.rows if isinstance(run, PlannedAnalyzeRun)]
    assert len(pairs) == 4
    for run in pairs:
        (left,), (right,) = run.inputs["left"], run.inputs["right"]
        assert left.producer.row == right.producer.row

    analyze["inputs"]["right"]["where"]["clauses"][0]["mass"] = reordered[:1]
    (problem,) = compile_project(Project.model_validate(definition), operations=_operations()).diagnostics
    assert (problem.step, problem.path) == ("analyze", "sweep.combination")
    assert "one to one" in problem.detail


def _request_ids(definition):
    plan = compile_project(Project.model_validate(definition), operations=_operations())
    assert not plan.diagnostics, plan.diagnostics
    return plan, {element.key.name: element.request_id for element in plan.elements.values()}


def _figures_by(definition):
    """Three figures of the summary, split by member, rate and mass, or mass."""
    documents = definition["documents"]
    views = documents["velocity-analysis"]["payload"]["views"]
    for name, group in (("rates", ["rate", "mass"]), ("masses", ["mass"])):
        figure = deepcopy(documents["velocity-figure"])
        figure["payload"]["layers"]["bounds"] |= {"group": group, "style": {"label": " ".join(f"{{{g}}}" for g in group)}}
        documents[f"{name}-figure"] = figure
        views[name] = deepcopy(views["profile"]) | {"figure": {"document": f"{name}-figure"}}
    return definition


def test_a_rename_recomputes_no_operation_and_redraws_the_figures_that_print_the_name():
    base = _figures_by(_two_model_definition({"nominal": ("light", 0.5), "heavy": ("heavier", 3)}))
    plan, before = _request_ids(base)
    operations = {name for name, request in before.items() if request.startswith("analyze:")}
    assert operations == {"align", "summarize"}
    renamed = deepcopy(base)
    renamed["steps"]["conditions"]["sweep"]["axes"]["mass"]["values"]["nominal"]["label"] = "Nominal test load"
    plan, after_rename = _request_ids(renamed)
    assert {name for name in before if before[name] != after_rename[name]} == {"profile", "rates", "masses"}
    (profile,) = (element for element in plan.elements.values() if element.key.name == "profile")
    spec = decode_request(plan.requests[profile.request_id], plan.documents.__getitem__).spec
    assert any("Nominal test load" in label for label in spec.names["member"].values())


def test_a_key_two_selections_share_is_qualified_by_its_step_and_kept_across_their_edits():
    def keys(definition):
        plan = compile_project(Project.model_validate(definition), operations=_operations())
        assert not plan.diagnostics, plan.diagnostics
        (run,) = (run for run in plan.rows if isinstance(run, PlannedAnalyzeRun))
        return sorted(binding.member.key for binding in run.inputs["states"])

    base = _two_model_definition()
    before = keys(base)
    assert {key.split("/")[0] for key in before} == {"conditions", "conditions_b"}
    edited = deepcopy(base)
    edited["steps"]["conditions_b"]["base"]["inline"]["params"]["seed"] += 1
    assert keys(edited) == before


def test_a_duplicate_step_read_in_place_of_the_original_plans_the_same_operations():
    base = _two_model_definition({"nominal": ("light", 0.5), "heavy": ("heavier", 3)})
    _, before = _request_ids(base)
    duplicated = deepcopy(base)
    duplicated["steps"]["conditions_copy"] = deepcopy(duplicated["steps"]["conditions"]) | {"label": "Copy"}
    duplicated["steps"]["analyze"]["inputs"]["states"][0] = {"step": "conditions_copy"}
    _, after = _request_ids(duplicated)
    assert {name: after[name] for name in ("align", "summarize")} == {name: before[name] for name in ("align", "summarize")}


def test_two_roles_over_the_same_members_agree_on_label_ids():
    definition = _two_model_definition({"nominal": ("light", 0.5), "heavy": ("heavier", 3)})
    definition["documents"]["velocity-analysis"]["payload"]["inputs"]["again"] = {"kind": "dataset"}
    analyze = definition["steps"]["analyze"]["inputs"]
    analyze["again"] = deepcopy(analyze["states"])
    plan = compile_project(Project.model_validate(definition), operations=_operations())
    (run,) = (run for run in plan.rows if isinstance(run, PlannedAnalyzeRun))
    states, again = ([binding.member.labels for binding in run.inputs[role]] for role in ("states", "again"))
    assert states == again
    assert len({labels["source"].value_id for labels in states}) == 2
