"""A mapped operation is one element with several requests: member ids by label name, addresses, projections."""

from copy import deepcopy

from feedbax.contracts.project import Project
from feedbax.host import HostClient
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanRead
from tests.support.application_registry import application_registries
from tests.support.commands import command
from tests.support.saved_project import save_project
from tests.support.list_inputs import two_model_definition
from tests.support.list_subsets import listed_best
from tests.support.map_dims import MASSES, _card, _compile, operations_of, _plan

PROJECT = "mapped"


def _mapped(operation="map_probe.align_each", **params):
    definition = two_model_definition(MASSES)
    align = operations_of(definition)["align"]
    align["operation"] = operation
    align["params"] |= params
    return definition


def _members(definition):
    return {element.key.member: element.request_id for element in _card(_plan(definition)).requests("align")}


def test_member_ids_name_label_values_and_a_model_edit_changes_only_the_requests_that_read_it():
    definition = _mapped()
    before = _members(definition)
    assert len(before) == 8
    assert "source=conditions,model=train,mass=nominal" in before
    edited = deepcopy(definition)
    edited["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] += 1
    after = _members(edited)
    assert after.keys() == before.keys()
    changed = {member for member in before if before[member] != after[member]}
    assert changed == {member for member in before if ",model=train," in member}
    assert len(changed) == 4


def test_whole_taken_roles_with_different_labels_carry_the_role_the_output_names_or_are_refused():
    definition = _mapped()
    operations = operations_of(definition)
    whole = operations_of(two_model_definition(MASSES))["align"]["operation"]
    operations["pair"] = {
        "label": "Pair",
        "operation": "map_probe.pair", "params": {"ddof": 0, "bounds_scale": 1.0},
        "inputs": {"left": {"input": "states"}, "right": {"element": "align", "product": "velocity"}},
    }
    (problem,) = (problem for problem in _compile(definition).diagnostics if problem.element == "pair")
    assert problem.path == "payload.operations.pair"
    operations["pair"]["operation"] = "map_probe.pair_left"
    card = _card(_plan(definition))
    (paired,) = card.requests("pair")
    assert {entry.key for entry in paired.entries} == {binding.member.key for binding in paired.inputs["left"]}
    assert len(paired.entries) == 8
    operations["pair"]["operation"] = "map_probe.pair"
    operations["align"]["operation"] = whole
    assert not [problem for problem in _compile(definition).diagnostics if problem.element == "pair"]


def _status(state, root, *addresses):
    code, out, err = command(state, "status", root, *addresses)
    assert code == 0, err
    return [line.split("\t")[0] for line in out.splitlines()[1:]]


def test_a_mapped_element_is_one_entry_in_each_projection_and_addresses_select_its_requests(
    probe_operations, tmp_path, monkeypatch, backend_at,
):
    monkeypatch.setattr(
        HostClient, "jobs_snapshot", lambda self, **_: {"cursor": {"instance": "one", "position": 0}, "jobs": []},
    )
    monkeypatch.setenv("FEEDBAX_HOME", str(tmp_path / "home"))
    folders = ProjectFolderService(tmp_path / "projects", application_registries(operations=probe_operations))
    state = backend_at(tmp_path / "projects")
    root = tmp_path / "projects" / PROJECT
    save_project(folders.root / PROJECT, Project.model_validate(_mapped()))

    view = ProjectPlanRead.without_history(folders.read_plan(PROJECT, revision=None))
    (row,) = (row for row in view.status_rows() if getattr(row.key, "name", None) == "align")
    assert len(row.requests) == 8
    (element,) = (element for element in view.window_map().analysis_elements if element.name == "align")
    assert len(element.requests) == 8
    assert element.requests[0].labels == {"source": "conditions", "model": "train", "mass": "nominal"}

    assert len(printed := _status(state, root, "align")) == 8
    assert "analyze/align:source=conditions,model=train,mass=nominal" in printed
    assert _status(state, root, printed[0]) == [printed[0]]
    assert len(_status(state, root, "align:model=train")) == 4
    code, _, err = command(state, "status", root, "align:model=nobody")
    assert code == 2 and "names nothing" in err

    save_project(folders.root / PROJECT, Project.model_validate(_mapped("map_probe.align_over", whole=["source", "mass"])))
    assert _status(state, root, "align:model=train") == ["analyze/align:model=train"]
    save_project(folders.root / PROJECT, Project.model_validate(_mapped("map_probe.align_over", whole=["source"])))
    assert sorted(_status(state, root, "align:model=train")) == [
        f"analyze/align:model=train,mass={mass}" for mass in ("heavier", "heavy", "light", "nominal")
    ]

    for row in _status(state, root, "conditions"):
        assert "==" not in row and "@" not in row.partition(":")[2]
        assert _status(state, root, row) == [row]


def test_a_ranked_list_row_is_printed_and_selected_by_its_rank_key(tmp_path, monkeypatch, backend_at):
    monkeypatch.setattr(
        HostClient, "jobs_snapshot", lambda self, **_: {"cursor": {"instance": "one", "position": 0}, "jobs": []},
    )
    monkeypatch.setenv("FEEDBAX_HOME", str(tmp_path / "home"))
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    state = backend_at(tmp_path / "projects")
    root = tmp_path / "projects" / "ranked"
    save_project(folders.root / "ranked", Project.model_validate(listed_best()))

    printed = _status(state, root, "baseline")
    assert "baseline:subject=train/rank-1" in printed
    assert _status(state, root, "baseline:subject=train/rank-1") == ["baseline:subject=train/rank-1"]
    for row in printed:
        assert _status(state, root, row) == [row]
