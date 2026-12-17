"""An Evaluate makes, for a reader that will run, a field its step does not keep."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta

from feedbax.contracts.effective_success import NotKeptProduct
from feedbax.contracts.rollout_dataset import EPOCH_FIELDS
from feedbax.persistence.collection import apply_collection, keep_plan
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.liveness import Days, plan_collection
from feedbax.persistence.outputs import Bound, InStore, Names, Read, read_result, resolve
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from tests.support.held_outputs import Session, _definition, _session
from tests.support.host import wait_until

pytest_plugins = ["tests.support.held_outputs"]

TASK = "/v1/task/"
VARIABLE = "/v1/task/variable/"


def _keeping_task_fields(others: int = 0) -> dict:
    """The held-outputs project with its Evaluate keeping only its Task's fields and ``summary``, and ``others`` more
    Evaluate steps that nothing reads."""
    definition = _definition(True)
    baseline = definition["steps"]["baseline"] | {"keep": False, "keep_outputs": {TASK: True}}
    definition["steps"]["baseline"] = baseline
    for index in range(others):
        inline = baseline["base"]["inline"]
        definition["steps"][f"other-{index}"] = baseline | {"label": f"Other {index}", "base": {"inline": (
            inline | {"params": inline["params"] | {"seed": 100 + index}}
        )}}
    return definition


@contextmanager
def _demand(tmp_path, host, monkeypatch, name: str = "demand", *, others: int = 0):
    with _session(tmp_path, host, monkeypatch, name, definition=_keeping_task_fields(others)) as session:
        yield session


def _receipt(session: Session, job: dict):
    view = SuccessView(session.store)
    ref = view.attempt_ref(job["id"])
    assert ref is not None
    return ref, view.read_receipt(ref)


def _evaluate(jobs: dict[str, dict]) -> dict:
    (job,) = (job for request, job in jobs.items() if request.startswith("evaluate:"))
    return job


def test_a_reader_of_fields_its_evaluate_does_not_keep_runs_it_again_for_them_alone(own_host, tmp_path, monkeypatch):
    """Caught: a reader of a field its Evaluate does not keep is refused; the Evaluate is reused without the field;
    its later attempt writes the kept fields again, keeps the reader's or does not restate the kept ones; the reader
    binds any receipt but the result's newest, or is not current once it has."""
    with _demand(tmp_path, own_host, monkeypatch) as session:
        first_ref, first = _receipt(session, _evaluate(session.submit("first", steps=("baseline",))))
        kept = {product.name for product in first.products["states"]}
        assert any(name.startswith(TASK) for name in kept) and all(
            name == "summary" or name.startswith(TASK) for name in kept
        ), kept

        jobs = session.submit("readers")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}, jobs
        later_ref, later = _receipt(session, _evaluate(jobs))
        assert later.supersedes == first_ref and later.effective == first.effective
        (summary, *made) = later.products["states"]
        restated = {product.name: product for product in first.products["states"] if product.name != "summary"}
        made = [product for product in made if product.name not in restated]
        assert summary.name == "summary" and made
        assert all(isinstance(product, NotKeptProduct) for product in made)
        assert {product.name: product for product in later.products["states"] if product.name in restated} == restated

        reader = session.element(jobs, "align")
        _, read = _receipt(session, reader)
        bound = {item.selection.member: item.selection.receipt.sha256 for item in read.inputs["states"]}
        assert set(bound.values()) == {later_ref.sha256}, bound
        assert {item["disposition"] for item in session.admit("again")["items"]} == {"reused"}


def test_a_results_kept_outputs_stay_held_when_the_readers_that_caused_a_later_attempt_are_no_longer_stated(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a kept output of a current result removed by collection because a later attempt that added other
    outputs did not restate it; status listing as kept an output collection has removed. The earlier attempt is a
    past result."""
    with _demand(tmp_path, own_host, monkeypatch) as session:
        evaluate = _evaluate(session.submit("first", steps=("baseline",)))
        readers = session.submit("readers")
        request = evaluate["request"]
        later = _evaluate(readers)
        assert later["id"] != evaluate["id"]
        reader_attempts = {job["id"] for key, job in readers.items() if key != request}
        store, later_on = session.store, datetime.now(UTC) + timedelta(days=30)
        view = SuccessView(store)
        current = view.authored_ref(request)
        assert current is not None
        listed = list(read_result(view, current).items())
        stated = {
            (role, product.name) for role, products in view.read_receipt(current).products.items()
            for product in products if not isinstance(product, NotKeptProduct)
        }
        assert {(output.role, output.product.name) for output in listed if output.state == "kept"} <= stated, listed

        summaries = ReceiptSummaries(None)
        plan = plan_collection(store, stated={request}, keep=Days(0), now=later_on, summaries=summaries)
        due = {item.attempt for item in plan.due}
        assert reader_attempts | {evaluate["id"]} <= due and later["id"] not in due, plan.due
        apply_collection(
            store, keep_plan(store, plan), source="test", stated={request}, keep=Days(0), keep_removed=Days(14), now=later_on,
            summaries=summaries,
        )

        view = SuccessView(store)
        assert list(read_result(view, current).items()) == listed
        kept = [output for output in listed if output.state == "kept"]
        assert any(output.product.name.startswith(TASK) for output in kept), listed
        for output in kept:
            (bound,) = resolve(Read(request, output.role, Names((output.product.name,))), view)
            assert isinstance(bound, Bound) and isinstance(bound.where, InStore), (output, bound)
            assert all(store.object_path(ref).exists() for ref in success_content_objects(store, bound.content)), output

        unstated = plan_collection(store, stated=set(), keep=Days(0), now=later_on, summaries=summaries)
        assert later["id"] in {item.attempt for item in unstated.due}, unstated


def test_a_later_attempt_is_charged_to_the_volumes_only_what_it_makes(own_host, tmp_path, monkeypatch):
    """Caught: a later attempt of an Evaluate counted against the Store's volume at every output its step keeps, though
    it writes again only ``summary``; or the outputs it makes for its readers and does not keep counted against neither
    volume."""
    from feedbax import jobs as job_service

    taken: list[tuple[tuple[object, int], ...]] = []
    take = job_service._VolumeSpace.take
    monkeypatch.setattr(job_service._VolumeSpace, "take", lambda self, *sizes: taken.append(sizes) or take(self, *sizes))
    with _demand(tmp_path, own_host, monkeypatch) as session:
        session.submit("first", steps=("baseline",))
        ((_, first_kept), (_, first_held)) = taken[-1]
        taken.clear()
        session.submit("readers")
        ((_, later_kept), (_, later_held)) = taken[0]
    assert first_held == 0 and later_kept < first_kept and later_held > 0, (first_kept, later_kept, later_held)


def test_a_reader_whose_evaluate_ends_without_its_field_ends_with_that_problem(own_host, tmp_path, monkeypatch):
    """Caught: a reader whose Evaluate succeeded without a field it names stays queued, or fails as if its input were
    damaged."""
    from feedbax import jobs as job_service
    from feedbax.contracts.outputs import SUMMARY, Custody

    with _demand(tmp_path, own_host, monkeypatch) as session:
        session.submit("first", steps=("baseline",))
        monkeypatch.setattr(job_service, "_later_attempt", lambda *_: {SUMMARY: Custody.KEPT.stored})
        jobs = session.submit("readers")
        assert _evaluate(jobs)["state"] == "succeeded"
        reader = session.element(jobs, "align")
        assert (reader["state"], reader["outcome"]["error"]["code"]) == ("blocked", "producer_ended_without"), reader


def test_an_automatic_run_of_readers_of_a_field_not_held_admits_nothing(own_host, tmp_path, monkeypatch):
    """Caught: an automatic run admits a reader of an Evaluate's field that no attempt keeps and the Host no longer
    holds, so it fails in its worker, or starts the Evaluate's later attempt; or the reader of that reader is sent to
    the Host with an edge to a run it never admitted, which refuses the whole submission."""
    from feedbax.jobs import JobService

    with _demand(tmp_path, own_host, monkeypatch) as session:
        session.submit("first", steps=("baseline",))
        jobs = session.submit("readers")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}, jobs
        stale = {session.element(jobs, name)["request"] for name in ("align", "summarize")}
        reusable = JobService._reusable
        monkeypatch.setattr(JobService, "_reusable", lambda self, candidate, *args, **kwargs: (
            "its input changed" if candidate.request in stale else reusable(self, candidate, *args, **kwargs)
        ))
        before = {job["id"] for job in session.host.jobs()}

        submission = session.admit_automatic("automatic", "analyze")

        items = {item["run_key"].rpartition("/")[2]: item for item in submission["items"]}

        assert {key: item["disposition"] for key, item in items.items()} == {"align": "rejected", "summarize": "rejected"}
        assert items["align"]["reason"]["code"] == "output_not_kept", items
        assert {job["id"] for job in session.host.jobs()} == before


def _reader_admission_calls(tmp_path, monkeypatch, host, *, kept: bool, others: int = 0, earlier: int = 2) -> Counter[str]:
    """The Host calls of admitting the reader of an Evaluate already run ``earlier`` times, which keeps the fields it
    reads if ``kept``, in a project with ``others`` more Evaluate steps. The backend's first admission reads the Host's
    evidence whole and later ones read what changed, so every variation runs the Evaluate at least twice first."""
    from feedbax.host.client import HostClient

    project = f"read-{kept}-{others}-{earlier}"
    definition = _keeping_task_fields(others)
    if kept:
        del definition["steps"]["baseline"]["keep"], definition["steps"]["baseline"]["keep_outputs"]
    with _session(tmp_path, host, monkeypatch, project, definition=definition) as session:
        for attempt in range(earlier):
            session.submit(f"earlier-{attempt}", steps=("baseline",), again_baseline=attempt > 0)
        calls: Counter[str] = Counter()
        call = HostClient._call
        with monkeypatch.context() as patch:
            patch.setattr(HostClient, "_call", lambda self, op, **request: calls.update((op,)) or call(self, op, **request))
            submission = session.admit("readers")
        jobs = session.settle(submission)
    assert {job["state"] for job in jobs.values()} == {"succeeded"}, jobs
    return calls


def test_admitting_readers_of_fields_an_evaluate_does_not_keep_calls_the_host_as_often_as_of_kept_ones(
    own_host, tmp_path, monkeypatch,
):
    """Caught: deciding what an Evaluate makes for its readers, or whether it must run again for them, calls the Host
    more often than reusing it would, or as often as the rest of the project or the Evaluate's history."""
    def calls(name: str, **sizes) -> Counter[str]:
        return _reader_admission_calls(tmp_path / name, monkeypatch, own_host, **sizes)

    base = calls("kept", kept=True)
    assert calls("not-kept", kept=False) == base, base
    assert calls("rest", kept=False, others=2) == base
    assert calls("history", kept=False, earlier=4) == base



def test_replay_of_an_evaluate_whose_positions_are_not_kept_answers_not_kept_until_recompute_result_makes_them(
    own_host, tmp_path, monkeypatch,
):
    """Caught: replay of an Evaluate whose positions are not kept fails as damage instead of answering not kept;
    Recompute Result on an Evaluate run starts nothing, keeps the positions in the Store, writes the kept outputs again
    or under another result, or makes outputs the replay cannot read from the Host; it starts again while they are
    held; the hold outlives its lapse; once it has lapsed, Recompute Result starts nothing."""
    from feedbax.host import held_outputs

    key = {"variant": "default", "step": "baseline", "row": "default"}
    with _demand(tmp_path, own_host, monkeypatch) as session:
        evaluate = _evaluate(session.submit("first", steps=("baseline",)))
        api = f"/api/projects/{session.project}"
        revision = session.client.post(api + "/op/readProject", json={}).json()["revision"]

        def replay(job: dict):
            return session.client.post(f"{api}/evaluate-replay", json={
                "revision": revision, "key": key, "job_id": job["id"], "show": {"kind": "trials"},
            })

        def recompute(token: str):
            response = session.client.post(f"{api}/result-keeping/recompute", json={
                "revision": revision, "token": token, "key": key, "request_ids": [evaluate["request"]],
            })
            assert response.status_code == 202, response.text
            return response.json()["submissions"]

        refused = replay(evaluate)
        (not_kept,) = refused.json()["refusals"]
        assert refused.status_code == 422 and not_kept["code"] == "output_not_kept", refused.text

        first_ref, first = _receipt(session, evaluate)
        (submission,) = recompute("replay-recompute-once")
        made = _evaluate(session.settle(submission))
        assert made["state"] == "succeeded" and made["id"] != evaluate["id"], made
        made_ref, receipt = _receipt(session, made)
        assert receipt.supersedes == first_ref and receipt.effective == first.effective
        stated = {product.name: product for product in receipt.products["states"]}
        assert all(stated[product.name] == product for product in first.products["states"][1:]), receipt
        viewed = {item.split("/", 1)[1] for item in not_kept["outputs"]}
        assert {
            product.name for product in receipt.products["states"] if isinstance(product, NotKeptProduct)
        } >= viewed
        positions = {name for name in viewed if name.startswith("/v1/model/")}
        shown = replay(made)
        assert shown.status_code == 200, shown.text
        drawn = shown.json()["drawn"]
        assert all(
            len(trial.get("states", {}) | drawn["shared"].get("states", {})) == len(positions) for trial in drawn["trials"]
        ) and positions, drawn
        assert recompute("replay-recompute-held") == []

        monkeypatch.setattr(held_outputs, "HOLD_SECONDS", 0.0)
        renewed = session.client.post(f"{api}/result-keeping/holds", json={"request_ids": [evaluate["request"]]})
        assert renewed.status_code == 204, renewed.text
        wait_until(lambda: replay(made).status_code == 422)

        monkeypatch.setattr(held_outputs, "HOLD_SECONDS", 3600.0)
        (submission,) = recompute("replay-recompute-lapsed")
        again = _evaluate(session.settle(submission))
        _, remade = _receipt(session, again)
        assert remade.supersedes == made_ref and remade.effective == first.effective
        assert replay(again).status_code == 200


def test_a_figure_on_its_trial_clock_reads_every_evaluate_output_of_a_result_that_took_two_attempts(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a figure drawn on its trial clock misses an output an earlier attempt of the Evaluate's result made,
    because the later attempt did not restate it, and the clock cannot be read."""
    from feedbax.contracts.project import Project
    from feedbax.host import light_worker
    from tests.support.saved_project import save_project

    definition = _keeping_task_fields()
    with _session(tmp_path, own_host, monkeypatch, "figure", definition=definition) as session:
        first_ref, _ = _receipt(session, _evaluate(session.submit("first", steps=("baseline",))))
        definition["steps"]["baseline"]["keep_outputs"]["/v1/model/"] = True
        save_project(tmp_path / session.project, Project.model_validate(definition))
        jobs = session.submit("readers")
        later_ref, _ = _receipt(session, _evaluate(jobs))
        _, read = _receipt(session, session.element(jobs, "align"))
        assert later_ref != first_ref
        assert {item.selection.receipt.sha256 for item in read.inputs["states"] if item.selection is not None} == {later_ref.sha256}

        with ExitStack() as stack:
            (recorded,) = light_worker._recorded_figure_trials(
                SuccessView(session.store), {"states"}, read.inputs, stack, None,
            )["states"]
            clock, _ = recorded.read_trial("left", (0, 0))
        assert clock.timeline


POSITION = "/v1/model/state/plant/effector~1position"


def test_a_figures_mean_over_outputs_not_kept_answers_not_kept_until_recompute_result_makes_them_held(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a figure's Mean read after its job released a bound Evaluate position fails as a conflict or with the
    worker's text instead of answering not kept; Recompute Result on the figure starts nothing, or leaves the output
    released once the figure has run again; the Mean does not name the Evaluate as a request whose outputs the window
    holds; or the clock reads a per-trial Task variable, which ``summary`` holds, as an output of its own."""
    definition = _keeping_task_fields()
    task = definition["documents"]["task"]["payload"]
    task["variables"]["catch"] = {"label": "Catch", "type": {"base": "boolean"}, "value": "B(0.5)"}
    task["validation_trials"]["left"]["variables"]["catch"] = False
    task["validation_trials"]["right"]["variables"]["catch"] = True
    definition["documents"]["velocity-analysis"]["payload"]["views"] = {"path": {
        "label": "Path", "inputs": {"states": {"input": "states"}}, "figure": {
            "data": ["states"], "layout": {"path": {"row": 1, "col": 1}},
            "layers": {"path": {"role": "states", "panel": "path", "mark": "line", "group": ["condition", "trial"], "encode": {
                "x": "state_time",
                "y": {"variable": POSITION, "select": {"xy": {"index": 0}}},
            }}},
        },
    }}
    with _session(tmp_path, own_host, monkeypatch, "figure-mean", definition=definition) as session:
        api = f"/api/projects/{session.project}"
        revision = session.client.post(api + "/op/readProject", json={}).json()["revision"]
        jobs = session.submit("first")
        evaluate = _evaluate(jobs)["request"]
        (figure,) = (job for request, job in jobs.items() if request.startswith("render:"))
        assert figure["state"] == "succeeded", figure

        def mean(job: dict):
            return session.client.post(f"{api}/figures/mean", json={
                "revision": revision, "job_id": job["id"], "mean": {"align": "move"},
            })

        refused = mean(figure)
        assert refused.status_code == 422, refused.text
        (not_kept,) = refused.json()["refusals"]
        assert (not_kept["code"], not_kept["producer"]) == ("output_not_kept", evaluate), not_kept
        assert {output.removeprefix("states/") for output in not_kept["outputs"]} == {POSITION}, not_kept

        response = session.client.post(f"{api}/result-keeping/recompute", json={
            "revision": revision, "token": f"recompute-{tmp_path.name}",
            "key": {"variant": "default", "step": "analyze", "row": "default"}, "request_ids": [figure["request"]],
        })
        assert response.status_code == 202, response.text
        (submission,) = response.json()["submissions"]
        again = session.settle(submission)[figure["request"]]
        assert again["state"] == "succeeded" and again["id"] != figure["id"], again

        drawn = mean(again)
        assert drawn.status_code == 200, drawn.text
        assert evaluate in drawn.json()["holds"] and drawn.json()["figure"]["data"]


def _on_clock_definition() -> dict:
    """The held-outputs project whose Evaluate keeps only the position a figure on the trial clock draws."""
    definition = _definition(True)
    definition["steps"]["baseline"] |= {"keep": False, "keep_outputs": {POSITION: True}}
    definition["documents"]["velocity-analysis"]["payload"]["views"] = {"path": {
        "label": "Path", "inputs": {"states": {"input": "states"}}, "figure": {
            "data": ["states"], "layout": {"path": {"row": 1, "col": 1}},
            "layers": {"path": {"role": "states", "panel": "path", "mark": "line", "group": ["condition", "trial"], "encode": {
                "x": "state_time",
                "y": {"variable": POSITION, "select": {"xy": {"index": 0}}},
            }}},
        },
    }}
    return definition


def test_a_figure_on_the_trial_clock_draws_under_mean_with_no_output_of_its_evaluate_made_for_the_clock(
    own_host, tmp_path, monkeypatch,
):
    """Caught: the trial clock (the epoch fields and the discrete Task variables of each trial) is not in ``summary``,
    so an Evaluate that keeps only the position a figure on the clock draws makes the clock as outputs of their own,
    or the figure cannot be drawn under Mean once its job has ended."""
    definition = _on_clock_definition()
    with _session(tmp_path, own_host, monkeypatch, "clock", definition=definition) as session:
        jobs = session.submit("on-clock")
        _, receipt = _receipt(session, _evaluate(jobs))
        made = {product.name for product in receipt.products["states"]}
        assert not {name for name in made if name in EPOCH_FIELDS or name.startswith(VARIABLE)}, made
        (figure,) = (job for request, job in jobs.items() if request.startswith("render:"))
        assert figure["state"] == "succeeded", figure
        drawn = session.client.post(f"/api/projects/{session.project}/figures/mean", json={
            "revision": session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"],
            "job_id": figure["id"], "mean": {"align": "move"},
        })
        assert drawn.status_code == 200, drawn.text


def test_a_figures_mean_over_an_old_form_summary_whose_clock_outputs_are_neither_kept_nor_held_answers_not_kept_naming_the_evaluate(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a figure's Mean over an Evaluate whose ``summary`` was written before it held the trial clock, and
    whose clock outputs the Store does not keep and the Host does not hold, is refused as a conflict with the worker's
    text, or as damage, instead of `output_not_kept` naming the Evaluate whose row is to run again. The old form is the
    descriptor of ``summary`` without the clock: its clock is then the outputs `clock_fields` names."""
    from feedbax.host import light_worker
    from feedbax.persistence import evaluation_trial_records

    definition = _on_clock_definition()

    def old_form(summary):
        clockless = summary.model_copy(update={
            "variables": {key: field for key, field in summary.variables.items() if key not in EPOCH_FIELDS},
        })
        return evaluation_trial_records.clock_fields(clockless)

    with _session(tmp_path, own_host, monkeypatch, "old-clock", definition=definition) as session:
        jobs = session.submit("on-clock")
        evaluate = _evaluate(jobs)["request"]
        (figure,) = (job for request, job in jobs.items() if request.startswith("render:"))
        api = f"/api/projects/{session.project}"

        def mean():
            return session.client.post(f"{api}/figures/mean", json={
                "revision": session.client.post(api + "/op/readProject", json={}).json()["revision"], "job_id": figure["id"], "mean": {"align": "move"},
            })

        assert mean().status_code == 200
        monkeypatch.setattr(light_worker, "clock_fields", old_form)
        refused = mean()
        assert refused.status_code == 422, refused.text
        (not_kept,) = refused.json()["refusals"]
        assert (not_kept["code"], not_kept["producer"]) == ("output_not_kept", evaluate), not_kept
        assert {output.removeprefix("states/") for output in not_kept["outputs"]} <= set(EPOCH_FIELDS), not_kept


def test_a_figures_mean_that_cannot_be_taken_or_read_answers_a_declared_refusal(own_host, tmp_path, monkeypatch):
    """Caught: a Mean that names an epoch the trials did not record, or a Store file the read cannot open, reaches the
    window as a conflict carrying the exception's text instead of `cannot_run`, `object_in_trash` or `store_unreadable`."""
    from pathlib import Path

    from feedbax.persistence.trash import InTrash
    from feedbax.web.services import project_plan

    with _session(tmp_path, own_host, monkeypatch, "mean-refusals", definition=_on_clock_definition()) as session:
        (figure,) = (job for request, job in session.submit("on-clock").items() if request.startswith("render:"))
        api = f"/api/projects/{session.project}"

        def mean(align: str):
            return session.client.post(f"{api}/figures/mean", json={
                "revision": session.client.post(api + "/op/readProject", json={}).json()["revision"], "job_id": figure["id"], "mean": {"align": align},
            })

        def refusal(response, status: int) -> str:
            assert response.status_code == status, response.text
            (refused,) = response.json()["refusals"]
            return refused["code"]

        assert refusal(mean("not-an-epoch"), 422) == "cannot_run"

        def trashed(*_):
            raise InTrash("record", Path("object"))

        monkeypatch.setattr(project_plan, "read_effective_request", trashed)
        assert refusal(mean("move"), 422) == "object_in_trash"

        def missing(*_):
            raise FileNotFoundError("object")

        monkeypatch.setattr(project_plan, "read_effective_request", missing)
        assert refusal(mean("move"), 503) == "store_unreadable"



def test_a_figure_pooling_two_evaluates_of_different_epochs_asked_for_a_mean_answers_the_unmatched_clock(
    own_host, tmp_path, monkeypatch,
):
    """Caught: a figure of a Summarize over the runs of two Evaluates whose Tasks have different epochs, which has no
    one recorded clock for a plotted trial, fails under Mean as a defect or with a bare sentence instead of
    `mean_clock_unmatched` naming the trial."""
    from copy import deepcopy

    definition = _on_clock_definition()
    other = deepcopy(definition["documents"]["task"])
    other["payload"]["epochs"] = {
        "hold": {"label": "hold", "end": {"kind": "length", "length": "2 st"}}, "move": {"label": "move", "end": {"kind": "rest"}},
    }
    definition["documents"]["task-b"] = other
    twin = deepcopy(definition["steps"]["baseline"]) | {"label": "Twin"}
    twin["inputs"]["task"] = {"kind": "task", "source": {"document": "task-b"}}
    definition["steps"]["twin"] = twin
    definition["steps"]["analyze"]["inputs"]["states"] = [{"step": "baseline"}, {"step": "twin"}]
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["operations"]["pool"] = {
        "label": "Pool", "operation": "feedbax.summarize", "inputs": {"dataset": {"input": "states"}},
        "params": {"variable": POSITION, "over": ["source"], "ddof": 1},
    }
    path = analysis["views"]["path"]
    path["inputs"] = {"states": {"element": "pool", "product": "summary"}}
    path["figure"]["layers"]["path"]["encode"]["y"] = {"variable": "mean", "select": {"xy": {"index": 0}}}
    with _session(tmp_path, own_host, monkeypatch, "pooled-clocks", definition=definition) as session:
        jobs = session.submit("pooled", steps=("baseline", "twin", "analyze"))
        (figure,) = (job for request, job in jobs.items() if request.startswith("render:"))
        assert figure["state"] == "succeeded", figure
        api = f"/api/projects/{session.project}"
        refused = session.client.post(f"{api}/figures/mean", json={
            "revision": session.client.post(api + "/op/readProject", json={}).json()["revision"], "job_id": figure["id"], "mean": {"align": "move"},
        })
        assert refused.status_code == 422, refused.text
        assert refused.json()["refusals"] == [{"code": "mean_clock_unmatched", "trial": "left"}], refused.text
