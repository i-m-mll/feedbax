"""Keep Result, Stop Keeping Result and Recompute Result, and the viewer holds that keep a recomputed output."""

from dataclasses import replace
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from feedbax import result_accounts
from feedbax.contracts.project import Project, StepBase, step_keep
from feedbax.contracts.project_resolution import compose_step
from feedbax.host import held_outputs
from feedbax.host.store import Store
from feedbax.persistence import artifact_custody
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.store_check import check_store
from feedbax.planner.compile_counts import Derivation, counting
from feedbax.home import CACHE_VARIABLE
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.contracts.refusal import Refused
from feedbax.web.services.result_keeping import ResultKeeping, _marks_edit
from feedbax.web.services.trial_scope import preview_stored
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from tests.support.host import wait_until
from tests.support.held_outputs import PRODUCER, READER, _definition, _session
from tests.support.saved_project import save_project
from tests.support.train_dataset_inputs import _ARMS, budget_project
from tests.support.host_rows import job_rows

pytest_plugins = ["tests.support.held_outputs"]


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _host_store(tmp_path: Path) -> tuple[Store, _Clock]:
    store = Store(tmp_path / "host.sqlite")
    clock = _Clock()
    store.held.clock = clock
    return store, clock


def _job(store: Store, job_id: str, request: str, state: str, payload: dict | None = None) -> None:
    job_rows(store.db).execute("INSERT INTO job_rows(id, project, store_id, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?,?)",
        (job_id, "p", "store", request, json.dumps({"payload": payload or {}}), "light", "{}", state),
    )


def _install(store: Store, tmp_path: Path, request: str, data: bytes, digest: str) -> Path:
    source = tmp_path / "scratch" / digest
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(data)
    with store.db:
        _job(store, f"made-{request}", request, "succeeded")
        store.held.install("store", request, "out", "out", f"made-{request}", source, digest, len(data))
    source.unlink()
    return store.held.root / artifact_custody.content_object_relative_path(digest)


def _released(store: Store) -> list[tuple[str, str, str, str]]:
    return store.held.release() if store.held.due() else []


def test_a_viewer_hold_keeps_an_output_ten_minutes_from_its_last_renewal_and_while_its_request_runs(tmp_path):
    store, clock = _host_store(tmp_path)
    path = _install(store, tmp_path, "analyze:p", b"held", "ab" * 32)
    store.hold_output("store", "/store", "analyze:p")
    assert store.held.release() == []

    clock.now += 599
    store.hold_output("store", "/store", "analyze:p")
    clock.now += 599
    assert _released(store) == [] and path.exists()

    with store.db:
        _job(store, "again", "analyze:p", "running")
    clock.now += 2
    assert _released(store) == [] and path.exists()

    with store.db:
        store.db.execute("UPDATE jobs SET state='succeeded' WHERE id='again'")
        store.held.ended("again", "store")
    assert _released(store) == [("store", "analyze:p", "out", "out")] and not path.exists()


def test_bytes_a_viewer_holds_are_held_now_but_not_held_for_failed_runs(tmp_path):
    store, _ = _host_store(tmp_path)
    _install(store, tmp_path, "analyze:viewed", b"viewed", "ab" * 32)
    _install(store, tmp_path, "analyze:failed", b"failed reader", "cd" * 32)
    store.hold_output("store", "/store", "analyze:viewed")
    with store.db:
        _job(store, "reader", "analyze:reader", "failed")
        store.db.execute("INSERT INTO job_reads(job, request) VALUES ('reader', 'analyze:failed')")
    held = store.held_totals()
    assert (held["bytes"], held["failed_bytes"]) == (len(b"viewed") + len(b"failed reader"), len(b"failed reader"))


def test_a_hold_names_the_held_objects_and_none_once_released(tmp_path):
    store, _ = _host_store(tmp_path)
    path = _install(store, tmp_path, "analyze:p", b"held", "ab" * 32)
    assert store.hold_output("store", "/store", "analyze:p") == {"out": {"out": str(path)}}
    assert store.db.execute("SELECT 1 FROM viewer_holds WHERE request='analyze:p'").fetchone() is not None
    assert store.hold_output("store", "/store", "analyze:unmade") == {}


def _authored(session) -> Project:
    folders = session.client.app.state.project_folders
    return folders.read_authored_snapshot(session.project, revision=None).project


def _notices(session) -> list[dict]:
    """The notices of the Analyze run's results, as a window that shows the run reads them."""
    revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
    response = session.client.post(f"/api/projects/{session.project}/run-details", json={
        "revision": revision, "keys": [{"variant": "default", "step": "analyze", "row": "default"}],
    })
    assert response.status_code == 200, response.text
    reply = response.json()
    (run,) = reply["runs"]
    return [item | {"notice": reply["notices"][item["notice"]]} for item in run.get("notices", [])]


def _keeping(session) -> ResultKeeping:
    return session.client.app.state.result_keeping


@pytest.mark.usefixtures("reader_fails")
def test_keep_result_on_a_held_output_keeps_the_same_result_and_its_readers_current(
    own_host, tmp_path, monkeypatch,
):
    with _session(tmp_path, own_host, monkeypatch) as session:
        jobs = session.submit("first")
        producer = session.element(jobs, PRODUCER)
        product = session.produced(producer)
        assert session.held(product)
        before, _ = session.shown(PRODUCER)
        noticed = _notices(session)

        _, _, kept = _keeping(session).set_keep(session.project, "analyze", PRODUCER, True)

        assert kept == (producer["request"],)
        assert session.in_store(product) and session.held(product)
        after, _ = session.shown(PRODUCER)
        assert after["result"]["job_id"] == producer["id"] and after["previous"] is None
        assert after["result"]["receipt"] != before["result"]["receipt"]
        for field in ("provenance", "size_bytes"):
            assert after["result"][field] == before["result"][field]
        assert _notices(session) == noticed
        assert after["result"]["validity"]["state"] == "current"
        stored = session.store.object_path(artifact_custody.ContentObjectRef((
            product.recorded.sha256, product.recorded.size,
        )))
        assert os.stat(stored).st_nlink == 1
        operation = _authored(session).documents["velocity-analysis"].payload["operations"][PRODUCER]
        assert "keep" not in operation
        shown, problems = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and "not_kept" not in shown["result"]
        assert not [problem for problem in problems if problem["code"] == "not_reproducible"]

        again = session.submit("upstream again", again_baseline=True)
        assert [job["state"] for request, job in again.items() if request.startswith("evaluate:")] == ["succeeded"]
        rerun = again.get(producer["request"])
        assert rerun is not None and rerun["state"] == "reused", rerun
        shown, problems = session.shown(PRODUCER)
        assert shown["status"] == "succeeded" and shown["result"]["job_id"] == producer["id"]

        for runs in (jobs, again):
            seen = session.client.post(f"/api/jobs/{session.element(runs, READER)['id']}/seen")
            assert seen.status_code == 200, seen.text
        wait_until(lambda: not session.held(product))  # Keep Result ended its hold: no reader needs it, so it goes.
        assert session.in_store(product)


def test_recompute_result_makes_only_the_released_output_and_holds_it_until_the_hold_lapses(
    own_host, tmp_path, monkeypatch,
):
    with _session(tmp_path, own_host, monkeypatch) as session:
        jobs = session.submit("first")
        product = session.produced(session.element(jobs, PRODUCER))
        wait_until(lambda: not session.held(product))  # The Host releases it on its tick after the reader ends.
        shown, _ = session.shown(PRODUCER)
        assert shown["result"]["not_kept"] is True
        revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
        base = f"/api/projects/{session.project}/operation-products/{revision}/{shown['result']['job_id']}"
        (role,) = shown["result"]["products"]
        descriptor = session.client.get(f"{base}/{role}")
        assert descriptor.status_code == 200, descriptor.text
        field = next(iter(descriptor.json()["variables"]))
        released = session.client.get(f"{base}/{role}/values", params={"field": field})
        (not_kept,) = released.json()["refusals"]
        assert released.status_code == 422 and not_kept["code"] == "output_not_kept"
        assert not_kept["descriptor"]["variables"].keys() == descriptor.json()["variables"].keys()

        response = session.client.post(f"/api/projects/{session.project}/result-keeping/recompute", json={
            "revision": revision, "token": "recompute-once", "request_ids": [shown["request_id"]],
            "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
        assert response.status_code == 202, response.text
        (submission,) = response.json()["submissions"]
        admitted = {item["job_id"] for item in submission["items"] if item["disposition"] == "admitted"}
        settled = session.settle(submission).values()
        assert {job["request"] for job in settled if job["id"] in admitted and job["state"] == "succeeded"} == {
            shown["request_id"],
        }
        assert session.held(product)
        shown, _ = session.shown(PRODUCER)
        values = session.client.get(
            f"/api/projects/{session.project}/operation-products/{revision}/{shown['result']['job_id']}/{role}/values",
            params={"field": field},
        )
        assert values.status_code == 200, values.text

        again = session.client.post(f"/api/projects/{session.project}/result-keeping/recompute", json={
            "revision": revision, "token": "recompute-held", "request_ids": [shown["request_id"]],
            "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
        assert again.status_code == 202 and again.json()["submissions"] == []

        monkeypatch.setattr(held_outputs, "HOLD_SECONDS", 0.0)
        renewed = session.client.post(
            f"/api/projects/{session.project}/result-keeping/holds", json={"request_ids": [shown["request_id"]]},
        )
        assert renewed.status_code == 204, renewed.text
        wait_until(lambda: not session.held(product))


@pytest.mark.usefixtures("reader_fails")
def test_an_output_another_store_holds_in_equal_bytes_is_not_read_for_a_store_whose_hold_ended(
    own_host, tmp_path, monkeypatch,
):
    with (
        _session(tmp_path, own_host, monkeypatch, "standing") as standing,
        _session(tmp_path, own_host, monkeypatch, "ended") as ended,
    ):
        (standing_jobs, standing_product), (ended_jobs, ended_product) = (
            (jobs, session.produced(session.element(jobs, PRODUCER)))
            for session in (standing, ended) for jobs in (session.submit("first"),)
        )
        assert standing_product.recorded == ended_product.recorded
        seen = ended.client.post(f"/api/jobs/{ended.element(ended_jobs, READER)['id']}/seen")
        assert seen.status_code == 200, seen.text
        wait_until(lambda: not ended.held(ended_product))
        assert standing.held(standing_product)

        for session, status in ((ended, 422), (standing, 200)):
            shown, _ = session.shown(PRODUCER)
            revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
            base = f"/api/projects/{session.project}/operation-products/{revision}/{shown['result']['job_id']}"
            (role,) = shown["result"]["products"]
            field = next(iter(session.client.get(f"{base}/{role}").json()["variables"]))
            read = session.client.get(f"{base}/{role}/values", params={"field": field})
            assert read.status_code == status, read.text


def test_keep_settings_are_written_only_where_they_differ_from_what_they_would_take(own_host, tmp_path, monkeypatch):
    with _session(tmp_path, own_host, monkeypatch) as session:
        keeping = _keeping(session)
        revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
        project = _authored(session)

        assert not keeping.keep_edit(session.project, revision, "analyze", PRODUCER, False).files
        kept = preview_stored(project, keeping.keep_edit(session.project, revision, "analyze", PRODUCER, True))
        assert "keep" not in kept.documents["velocity-analysis"].payload["operations"][PRODUCER]

        based = project.model_copy(update={"steps": project.steps | {
            "variant": project.steps["analyze"].model_copy(update={"base": StepBase(step="analyze"), "keep": False}),
        }})
        stopping, _ = _marks_edit(based, "analyze", {"keep": False})
        assert {
            (file.address.id, patch.op, getattr(patch, "value", None))
            for file in stopping.files for patch in file.patches
        } == {("analyze", "add", False), ("variant", "remove", None)}
        stopped = preview_stored(based, stopping)
        assert step_keep(stopped.steps, "variant") is False
        restored = preview_stored(stopped, _marks_edit(stopped, "analyze", {"keep": True})[0])
        assert restored.steps["analyze"].keep is None and step_keep(restored.steps, "variant") is True

        with pytest.raises(Refused) as refused:
            keeping.keep_edit(session.project, revision, "analyze", "no-such-node", True)
        assert refused.value.refusals[0].code == "not_an_operation"


@pytest.mark.parametrize("element", ["crossing", None])
def test_stop_keeping_result_is_refused_on_an_output_a_train_reads_compiling_only_its_readers(
    budget_bundle, tmp_path, element, monkeypatch,
):
    from feedbax.planner.compile_session import CompileSession

    session = CompileSession.__init__
    # A session compiles every step after the ones asked for; without that, the refusal's own demand is what compiles.
    monkeypatch.setattr(CompileSession, "__init__", lambda self, *args, **kwargs: session(self, *args, **kwargs | {"background": False}))
    raw = budget_project(arms=_ARMS)
    raw["steps"]["spare"] = raw["steps"]["calibration-low"] | {"label": "Spare"}
    folders = ProjectFolderService(tmp_path / "projects", budget_bundle)
    save_project(folders.root / "budgets", Project.model_validate(raw))
    revision = folders.read("budgets").revision
    keeping = ResultKeeping(folders, None, None, lambda: LONG_RUN_THRESHOLD)

    with counting(Derivation(compose_step, key=lambda arguments: arguments["step"])) as counts:
        with pytest.raises(Refused) as refused:
            keeping.keep_edit("budgets", revision, "calibration-low", element, False)

    node = "/steps/calibration-low" + ("" if element is None else f"/{element}")
    (read,) = refused.value.refusals
    assert (read.code, read.at.path, read.reader.step) == ("read_by_heavy_step", node, "campaign")
    composed = set(counts["compose_step"].inputs)
    assert "campaign" in composed and "spare" not in composed, composed
    assert not keeping.keep_edit("budgets", revision, "calibration-low", element, True).files


def test_stop_keeping_result_on_a_shared_document_is_refused_for_a_train_reading_another_step_of_it(
    budget_bundle, tmp_path,
):
    """Caught: the check reading only the addressed step's readers, when the edit of the shared Analysis document
    stops keeping the node in every step that uses it."""
    raw = budget_project(arms=_ARMS)
    raw["steps"]["calibration-spare"] = raw["steps"]["calibration-low"] | {"label": "Spare calibration"}
    folders = ProjectFolderService(tmp_path / "projects", budget_bundle)
    save_project(folders.root / "budgets", Project.model_validate(raw))
    keeping = ResultKeeping(folders, None, None, lambda: LONG_RUN_THRESHOLD)

    with pytest.raises(Refused) as refused:
        keeping.keep_edit("budgets", folders.read("budgets").revision, "calibration-spare", "crossing", False)

    (read,) = refused.value.refusals
    assert (read.code, read.at.path, read.reader.step) == ("read_by_heavy_step", "/steps/calibration-spare/crossing", "campaign")
    assert "calibration-high" in read.detail.lower().replace(" ", "-"), read.detail


@pytest.mark.usefixtures("reader_fails")
def test_keep_result_on_a_shared_document_puts_the_held_output_of_every_step_it_reaches_in_the_store(
    own_host, tmp_path, monkeypatch,
):
    """Caught: Keep Result marking the node kept in every step that uses its Analysis document but copying only the
    addressed step's held output to the Store."""
    with _session(tmp_path, own_host, monkeypatch, twin=True) as session:
        jobs = session.submit("first", steps=("baseline", "twin-baseline", "analyze", "twin"))
        producers = [job for job in jobs.values() if job["data"]["label"].endswith(PRODUCER.capitalize())]
        products = [session.produced(job) for job in producers]
        assert len(products) == 2 and all(session.held(product) for product in products)

        _, edit, kept = _keeping(session).set_keep(session.project, "analyze", PRODUCER, True)

        assert edit.reached == {"analyze", "twin"}
        assert sorted(kept) == sorted(job["request"] for job in producers)
        assert all(session.in_store(product) for product in products)


def test_stop_keeping_removes_nothing_and_retire_not_kept_releases_the_output_with_its_readers_current(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a mark alone removing stored bytes, a plan that changes the Store, a release that leaves its readers out
    of date or its run showing a status not checked, and a new reader that does not make the released output again."""
    from tests.support.commands import command

    with _session(tmp_path, own_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        view = SuccessView(session.store)
        ((output,),) = view.read_receipt(view.attempt_ref(producer["id"])).products.values()
        stored = session.store.object_path(artifact_custody.ContentObjectRef((output.content.sha256, output.content.size)))
        project = tmp_path / session.project
        state = session.client.app.state

        def retire(*argv):
            return command(state, "store", "retire", project, "--not-kept", *argv)

        _keeping(session).set_keep(session.project, "analyze", PRODUCER, False)
        assert stored.is_file()  # The mark alone removes nothing.

        before = sorted((path.relative_to(session.store.root), path.stat().st_size) for path in session.store.root.rglob("*"))
        code, out, err = retire(PRODUCER, "--json")
        assert code == 0, err
        listing = json.loads(out)
        (release,) = listing["releases"]
        assert release["request"] == producer["request"] and release["label"] == producer["data"]["label"]
        assert release["size"] == output.content.size and listing["refusals"] == []
        after = sorted((path.relative_to(session.store.root), path.stat().st_size) for path in session.store.root.rglob("*"))
        assert after == before  # The plan changes nothing.

        code, _, err = retire(READER)
        assert code == 2 and "marked kept" in err

        code, out, err = retire("--apply", listing["plan"], "--reason", "released by test")
        assert code == 0, err
        assert not stored.exists()
        assert check_store(session.store).findings == ()
        shown, problems = session.shown(PRODUCER)
        assert shown["result"]["job_id"] == producer["id"] and shown["result"]["not_kept"] is True
        read, _ = session.shown(READER)
        assert read["result"]["job_id"] == reader["id"] and read["result"]["validity"]["state"] == "current"
        code, out, _ = command(state, "result", "list", "--marked-not-kept", "--project-dir", project, "--json")
        assert code == 0 and json.loads(out)["results"] == []

        session.edit(f"/payload/operations/{READER}/params/ddof", 0)
        again = session.submit("new reader")
        remade, new_reader = session.element(again, PRODUCER), session.element(again, READER)
        assert (remade["state"], new_reader["state"]) == ("succeeded", "succeeded") and remade["id"] != producer["id"]
        assert remade["id"] in {edge["job_id"] for edge in new_reader["edges"]}
        assert session.produced(remade).recorded == output.content
        _, problems = session.shown(PRODUCER)
        assert not [problem for problem in problems if problem["code"] == "not_reproducible"]


def test_an_output_released_while_no_backend_ran_shows_as_not_kept_at_the_next_start(own_host, tmp_path, monkeypatch):
    """Caught: a backend that starts after a release shows the output as kept, from what an earlier backend kept of its
    reads, so the owner believes they still have it; or shows the output's reader out of date."""
    from tests.support.commands import command, command_on

    def started(cache: str) -> None:
        result_accounts._store_accounts.cache_clear()
        monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / cache))

    def read(session) -> tuple[dict, dict, str]:
        code, out, err = command(session.client.app.state, "result", "outputs", "analyze", "--project-dir", project, "--json")
        assert code == 0, err
        return session.shown(PRODUCER)[0]["result"], session.shown(READER)[0]["result"], out

    started("kept")
    with _session(tmp_path, own_host, monkeypatch, producer_kept=True) as session:
        project = tmp_path / session.project
        jobs = session.submit("first")
        _keeping(session).set_keep(session.project, "analyze", PRODUCER, False)
        before = read(session)
        assert "not_kept" not in before[0]
    assert list((tmp_path / "kept").rglob("reads.sqlite"))

    started("elsewhere")
    retire = ("store", "retire", project, "--not-kept", PRODUCER)
    code, out, err = command_on(own_host, tmp_path, *retire, "--json")
    assert code == 0, err
    code, _, err = command_on(own_host, tmp_path, *retire, "--apply", json.loads(out)["plan"], "--reason", "released by test")
    assert code == 0, err

    shown = []
    for cache in ("kept", "kept", "nothing"):
        started(cache)
        with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
            shown.append(read(replace(session, client=client)))
    assert shown[0] == shown[1] == shown[2]
    producer, reader, outputs = shown[0]
    assert producer["not_kept"] is True and producer["job_id"] == session.element(jobs, PRODUCER)["id"]
    assert reader["validity"]["state"] == "current" and outputs != before[2]


def test_remove_kept_results_releases_what_stop_keeping_result_named_and_a_refusal_leaves_the_mark_saved(
    own_host, tmp_path, monkeypatch,
):
    """Caught: Stop Keeping Result's edit not naming the kept results its mark leaves, a refused release undoing the
    mark or removing bytes or stating its refusal off the node, and a release that leaves its run looking kept, its
    reader out of date, or no record of the command that made it."""
    from feedbax.persistence.retirement import retirement_records

    with _session(tmp_path, own_host, monkeypatch, producer_kept=True) as session:
        jobs = session.submit("first")
        producer, reader = session.element(jobs, PRODUCER), session.element(jobs, READER)
        view = SuccessView(session.store)
        ((output,),) = view.read_receipt(view.attempt_ref(producer["id"])).products.values()
        stored = session.store.object_path(artifact_custody.ContentObjectRef((output.content.sha256, output.content.size)))
        folders = session.client.app.state.project_folders
        path = f"/api/projects/{session.project}/result-keeping"
        revision = folders.read_authored_snapshot(session.project, revision=None).revision

        edit = session.client.post(f"{path}/edit", json={
            "revision": revision, "step": "analyze", "element": PRODUCER, "keep": False,
        })
        assert edit.status_code == 200, edit.text
        kept = edit.json()["kept"]
        assert (kept["count"], kept["size_bytes"]) == (1, output.content.size)
        _keeping(session).set_keep(session.project, "analyze", PRODUCER, False)  # Studio saves the edit, then releases.

        refused = session.client.post(f"{path}/remove-kept", json={
            "command": "stopKeepingResult", "steps": ["analyze"], "element": PRODUCER, "plan": "0" * 64,
        })
        assert refused.status_code == 422
        (release,) = refused.json()["refusals"]
        assert (release["code"], release["at"]["path"]) == ("release_refused", f"/steps/analyze/{PRODUCER}")
        marked = folders.read_authored_snapshot(session.project, revision=None).project
        assert _keeping(session).marked_not_kept(session.project)[1] and stored.is_file()
        assert marked == folders.read_authored_snapshot(session.project, revision=None).project

        removed = session.client.post(f"{path}/remove-kept", json={
            "command": "stopKeepingResult", "steps": ["analyze"], "element": PRODUCER, "plan": kept["plan"],
        })
        assert removed.status_code == 200, removed.text
        assert (removed.json()["count"], removed.json()["size_bytes"]) == (1, output.content.size)
        assert not stored.exists() and check_store(session.store).findings == ()
        shown, _ = session.shown(PRODUCER)
        assert shown["result"]["job_id"] == producer["id"] and shown["result"]["not_kept"] is True
        read, _ = session.shown(READER)
        assert read["result"]["job_id"] == reader["id"] and read["result"]["validity"]["state"] == "current"
        (record,) = [record for name, record in retirement_records(session.store) if name == removed.json()["record"]]
        assert record.command is not None and record.command.actor.client == "studio"
        assert (record.command.command, record.command.subject, record.command.revision) == (
            "stopKeepingResult", f"/steps/analyze/{PRODUCER}",
            folders.read_authored_snapshot(session.project, revision=None).revision,
        )


def _keeping_task_fields() -> dict:
    """The held-outputs project with its Evaluate keeping only its Task's fields and ``summary``: a later attempt makes
    the fields its reader names, not kept."""
    definition = _definition(True)
    definition["steps"]["baseline"] |= {"keep": False, "keep_outputs": {"/v1/task/": True}}
    return definition


def _evaluate_job(jobs: dict[str, dict]) -> dict:
    (job,) = (job for request, job in jobs.items() if request.startswith("evaluate:"))
    return job


def _custody(state, project: Path) -> dict[str, str]:
    """Each output of the Evaluate's current result, as `feedbax result outputs` lists it."""
    from tests.support.commands import command

    code, out, err = command(state, "result", "outputs", "baseline", "--project-dir", project, "--json")
    assert code == 0, err
    ((result),) = json.loads(out)["results"]
    return {item["name"]: item["custody"] for item in result["outputs"]}


def test_an_evaluates_outputs_marked_not_kept_are_listed_and_released_alone_and_the_others_stay_kept(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a release of every kept output of an Evaluate's result, `summary` included; the listing naming outputs
    still marked kept; `--output` not reaching the step's marks; an output an earlier attempt kept still read as kept
    once released, when a later attempt is the current result."""
    from feedbax.contracts.outputs import SUMMARY
    from tests.support.commands import command

    with _session(tmp_path, own_host, monkeypatch, definition=_keeping_task_fields()) as session:
        first = _evaluate_job(session.submit("first", steps=("baseline",)))
        assert {job["state"] for job in session.submit("readers").values()} == {"succeeded"}
        state, project = session.client.app.state, tmp_path / session.project

        def run(*argv) -> str:
            code, out, err = command(state, *argv)
            assert code == 0, err
            return out

        before = _custody(state, project)
        kept = sorted(name for name, custody in before.items() if custody == "kept" and name != SUMMARY)
        assert len(kept) >= 3, before
        released, removed, left = kept[:3]

        run("result", "stop-keeping", "baseline", "--output", released, "--project-dir", project)
        (listed,) = json.loads(run("result", "list", "--marked-not-kept", "--project-dir", project, "--json"))["results"]
        assert [item["name"] for item in listed["outputs"]] == [released]
        plan = json.loads(run("store", "retire", project, "--not-kept", "baseline", "--json"))["plan"]
        run("store", "retire", project, "--not-kept", "baseline", "--apply", plan, "--reason", "released by test")
        run(
            "result", "stop-keeping", "baseline", "--output", removed, "--remove-kept", "--project-dir", project,
        )

        after = _custody(state, project)
        assert after[released] == after[removed] == "not_kept"
        assert {name for name, custody in after.items() if custody == "kept"} == {
            name for name, custody in before.items() if custody == "kept"
        } - {released, removed}
        assert after[left] == after[SUMMARY] == "kept"
        view = SuccessView(session.store)
        products = {
            product.name: product for product in view.read_receipt(view.attempt_ref(first["id"])).products["states"]
        }
        assert [session.store.object_path(artifact_custody.ContentObjectRef((
            products[name].recorded.sha256, products[name].recorded.size,
        ))).exists() for name in (released, removed, left, SUMMARY)] == [False, False, True, True]
        assert check_store(session.store).findings == ()
        assert json.loads(run("result", "list", "--marked-not-kept", "--project-dir", project, "--json"))["results"] == []


def test_an_output_only_an_earlier_result_keeps_is_not_listed_as_kept_by_the_current_one(
    own_host, tmp_path, monkeypatch,
):
    """Caught: the listing of kept results marked not kept reading the request's earlier results, so an output that a
    Run Again made not kept is listed, with the earlier result's bytes, as kept by a result `feedbax result outputs`
    shows not keeping it."""
    from feedbax.contracts.outputs import SUMMARY
    from tests.support.commands import command

    with _session(tmp_path, own_host, monkeypatch, definition=_keeping_task_fields()) as session:
        first = _evaluate_job(session.submit("first", steps=("baseline",)))
        state, project = session.client.app.state, tmp_path / session.project

        def listed() -> list[dict]:
            code, out, err = command(state, "result", "list", "--marked-not-kept", "--project-dir", project, "--json")
            assert code == 0, err
            return json.loads(out)["results"]

        released = min(name for name, custody in _custody(state, project).items() if custody == "kept" and name != SUMMARY)
        code, _, err = command(
            state, "result", "stop-keeping", "baseline", "--output", released, "--project-dir", project,
        )
        assert code == 0, err
        assert [[item["name"] for item in result["outputs"]] for result in listed()] == [[released]]

        again = _evaluate_job(session.submit("again", again_baseline=True, steps=("baseline",)))
        assert again["id"] != first["id"] and again["state"] == "succeeded", again
        assert _custody(state, project).get(released) != "kept"
        assert listed() == []


def test_keep_result_on_one_held_evaluate_output_stores_it_alone(
    own_host, tmp_path, monkeypatch, evaluate_reader_fails,
):
    """Caught: Keep Result reaching only Analyze nodes, storing every held output of the result and not the one named,
    or leaving its receipt naming it not kept."""
    from feedbax.contracts.effective_success import NotKeptProduct
    from tests.support.commands import command

    with _session(tmp_path, own_host, monkeypatch, definition=_keeping_task_fields()) as session:
        session.submit("first", steps=("baseline",))
        later = _evaluate_job(session.submit("readers"))
        view = SuccessView(session.store)
        held = [
            product for product in view.read_receipt(view.attempt_ref(later["id"])).products["states"]
            if isinstance(product, NotKeptProduct)
        ]
        assert len(held) >= 2
        chosen, *others = held

        state, project = session.client.app.state, tmp_path / session.project
        code, out, err = command(
            state, "result", "keep", "baseline", "--output", chosen.name, "--project-dir", project, "--json",
        )

        assert code == 0, err
        assert json.loads(out)["kept"] == [later["request"]]
        assert session.in_store(chosen) and not any(session.in_store(product) for product in others)
        custody = _custody(state, project)
        assert custody[chosen.name] == "kept" and {custody[product.name] for product in others} == {"held"}


def test_an_evaluates_output_kept_by_an_entry_that_is_gone_is_listed_and_released(
    own_host, tmp_path, monkeypatch,
):
    """Caught: the project-wide listing and `store retire --not-kept` considering only steps that set a mark, so an
    Evaluate that kept a Model output through a `keep_outputs` entry and then lost the entry, taking its kind's
    default, keeps the output in the Store and lists nothing."""
    from tests.support.commands import command

    prefix = "/v1/model/output/"
    definition = _definition(True)
    definition["steps"]["baseline"] |= {"keep_outputs": {prefix: True}}
    with _session(tmp_path, own_host, monkeypatch, definition=definition) as session:
        _evaluate_job(session.submit("first", steps=("baseline",)))
        state, project = session.client.app.state, tmp_path / session.project

        def run(*argv) -> str:
            code, out, err = command(state, *argv)
            assert code == 0, err
            return out

        custody = _custody(state, project)
        model = {name for name in custody if name.startswith(prefix)}
        assert model and {custody[name] for name in model} == {"kept"}
        run("result", "stop-keeping", "baseline", "--output", prefix, "--project-dir", project)
        assert "keep_outputs" not in json.loads((project / "steps" / "baseline.json").read_text())

        (listed,) = json.loads(run("result", "list", "--marked-not-kept", "--project-dir", project, "--json"))["results"]
        assert {item["name"] for item in listed["outputs"]} == model
        plan = json.loads(run("store", "retire", project, "--not-kept", "--json"))["plan"]
        run("store", "retire", project, "--not-kept", "--apply", plan, "--reason", "released by test")

        assert {name for name, custody in _custody(state, project).items() if custody == "kept"}.isdisjoint(model)
        assert json.loads(run("result", "list", "--marked-not-kept", "--project-dir", project, "--json"))["results"] == []
