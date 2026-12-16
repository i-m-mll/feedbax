"""`feedbax compare` in a backend: it reads the outputs of saved results, makes nothing, and exits by the comparison."""

import json

from feedbax.comparison import bounds_limit
from feedbax.contracts.comparison import Comparison
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project import Project
from feedbax.host import HostClient
from tests.support.application_registry import application_registries
from tests.support.commands import command
from tests.support.host import ended, wait_until
from tests.support.refusals import written_refusals
from tests.support.saved_project import save_project

pytest_plugins = ["tests.support.held_outputs"]

FIELD = "/v1/task/variable/speed-target"


def _run(state, inline_host, project, *selectors):
    code, out, err = command(state, "run", project, *selectors, "--json")
    assert code == 0, err
    for item in StudioJobSubmission.model_validate_json(out).items:
        ended(inline_host, item.job_id)


def test_an_output_compared_with_itself_agrees_and_different_outputs_fail_with_the_report(
    inline_host, tmp_path, backend_at, monkeypatch,
):
    """Caught: a comparison that opens the wrong result, exits 0 for outputs that do not line up, or accepts an
    argument that names no output."""
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.evaluate_observations import evaluate_reader

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    projects = tmp_path / "projects"
    save_project(ProjectFolderService(projects, application_registries()).root / "rollout", evaluate_reader(FIELD, [FIELD]))
    project = projects / "rollout"
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    _run(state, inline_host, project)

    def compare(first, second, *options):
        return command(state, "compare", first, second, *options, "--project-dir", project)

    code, out, err = compare(f"rollout#states/{FIELD}", f"rollout#states/{FIELD}", "--json")
    assert code == 0, err
    agreed = Comparison.model_validate_json(out)
    assert agreed.passed and agreed.fields and all(item.passed for item in agreed.fields)
    assert {item.name: item.relative for item in agreed.fields}[FIELD] == 0.0

    code, out, err = compare(f"rollout#states/{FIELD}", f"rollout#states/{FIELD}", "--bounds", f"{FIELD}=100", "--json")
    assert code == 0, err
    (spread,) = [item for item in Comparison.model_validate_json(out).fields if item.name == FIELD]
    assert spread.scaled_by == "its own value" and spread.tolerance == bounds_limit(100)
    assert compare(f"rollout#states/{FIELD}", f"rollout#states/{FIELD}", "--bounds", "no-draws", "--json")[0] == 2

    code, out, _ = compare(f"rollout#states/{FIELD}", "rollout#states/summary", "--json")
    assert code == 1
    differing = Comparison.model_validate_json(out)
    assert not differing.passed and any(not item.passed for item in differing.fields)
    code, out, _ = compare(f"rollout#states/{FIELD}", "rollout#states/summary")
    assert code == 1 and "differ" in out.splitlines()[-1]

    for first, second in [(f"rollout#states/{FIELD}", "rollout#states/nothing"), ("rollout", f"rollout#states/{FIELD}"), ("nope#a/b", f"rollout#states/{FIELD}")]:
        code, _, err = compare(first, second, "--json")
        assert code == 2 and written_refusals(err)


def test_a_held_output_is_compared_and_one_that_is_neither_kept_nor_held_is_refused_by_name(
    inline_host, tmp_path, backend_at, monkeypatch, reader_fails,
):
    """Caught: a comparison that reads a held output from the Store and finds nothing, or that makes an output the
    Store and the Host no longer have."""
    from feedbax.contracts.dataset import OutputNotKept
    from tests.support.held_outputs import PRODUCER, _definition
    from feedbax.web.services.project_folder import ProjectFolderService

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    projects = tmp_path / "projects"
    save_project(ProjectFolderService(projects, application_registries()).root / "held", Project.model_validate(_definition(False)))
    project = projects / "held"
    state = backend_at(projects, host=HostClient(inline_host.root, interpreter=None))
    _run(state, inline_host, project)

    code, out, err = command(state, "result", "outputs", f"analyze/{PRODUCER}", "--project-dir", project, "--json")
    (held,) = json.loads(out)["results"][0]["outputs"]
    assert held["custody"] == "held"
    output = f"analyze/{PRODUCER}#{held['role']}/{held['name']}"

    code, out, err = command(state, "compare", output, output, "--project-dir", project, "--json")
    assert code == 0, err
    assert Comparison.model_validate_json(out).passed

    reader_fails.clear()
    _run(state, inline_host, project, "analyze")

    def released():
        _, listed, _ = command(state, "result", "outputs", f"analyze/{PRODUCER}", "--project-dir", project, "--json")
        return json.loads(listed)["results"][0]["outputs"][0]["custody"] == "not_kept"

    wait_until(released)
    code, _, err = command(state, "compare", output, output, "--project-dir", project, "--json")
    assert code == 2
    (refusal,) = written_refusals(err)
    assert isinstance(refusal, OutputNotKept) and refusal.outputs == (f"{held['role']}/{held['name']}",)
