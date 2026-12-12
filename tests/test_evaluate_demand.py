"""An Evaluate makes, for a reader that will run, a field its step does not keep."""

from collections import Counter
from contextlib import contextmanager

from feedbax.contracts.effective_success import NotKeptProduct
from feedbax.persistence.effective_success import SuccessView
from tests.support.held_outputs import Session, _definition, _session

pytest_plugins = ["tests.support.held_outputs"]

TASK = "/v1/task/"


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


def test_a_reader_of_fields_its_evaluate_does_not_keep_runs_it_again_for_them_alone(inline_host, tmp_path, monkeypatch):
    """Caught: a reader of a field its Evaluate does not keep is refused; the Evaluate is reused without the field;
    its later attempt writes the kept fields again or keeps the reader's; the reader cannot bind the fields of both
    attempts, or is not current once it has."""
    with _demand(tmp_path, inline_host, monkeypatch) as session:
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
        assert summary.name == "summary" and made and not kept & {product.name for product in made}
        assert all(isinstance(product, NotKeptProduct) for product in made)

        reader = session.element(jobs, "align")
        _, read = _receipt(session, reader)
        bound = {item.selection.member: item.selection.receipt.sha256 for item in read.inputs["states"]}
        assert set(bound.values()) == {first_ref.sha256, later_ref.sha256}, bound
        assert {name for name, receipt in bound.items() if receipt == later_ref.sha256} <= {
            "summary", *(product.name for product in made)
        }
        assert {item["disposition"] for item in session.admit("again")["items"]} == {"reused"}


def test_a_later_attempt_is_charged_to_the_volumes_only_what_it_makes(inline_host, tmp_path, monkeypatch):
    """Caught: a later attempt of an Evaluate counted against the Store's volume at every output its step keeps, though
    it writes again only ``summary``; or the outputs it makes for its readers and does not keep counted against neither
    volume."""
    from feedbax import jobs as job_service

    taken: list[tuple[tuple[object, int], ...]] = []
    take = job_service._VolumeSpace.take
    monkeypatch.setattr(job_service._VolumeSpace, "take", lambda self, *sizes: taken.append(sizes) or take(self, *sizes))
    with _demand(tmp_path, inline_host, monkeypatch) as session:
        session.submit("first", steps=("baseline",))
        ((_, first_kept), (_, first_held)) = taken[-1]
        taken.clear()
        session.submit("readers")
        ((_, later_kept), (_, later_held)) = taken[0]
    assert first_held == 0 and later_kept < first_kept and later_held > 0, (first_kept, later_kept, later_held)


def test_a_reader_whose_evaluate_ends_without_its_field_ends_with_that_problem(inline_host, tmp_path, monkeypatch):
    """Caught: a reader whose Evaluate succeeded without a field it names stays queued, or fails as if its input were
    damaged."""
    from feedbax import jobs as job_service
    from feedbax.contracts.outputs import SUMMARY, Custody

    with _demand(tmp_path, inline_host, monkeypatch) as session:
        session.submit("first", steps=("baseline",))
        monkeypatch.setattr(job_service, "_later_attempt", lambda *_: {SUMMARY: Custody.KEPT.stored})
        jobs = session.submit("readers")
        assert _evaluate(jobs)["state"] == "succeeded"
        reader = session.element(jobs, "align")
        assert (reader["state"], reader["outcome"]["error"]["code"]) == ("blocked", "producer_ended_without"), reader


def test_an_automatic_run_of_readers_of_a_field_not_held_admits_nothing(inline_host, tmp_path, monkeypatch):
    """Caught: an automatic run admits a reader of an Evaluate's field that no attempt keeps and the Host no longer
    holds, so it fails in its worker, or starts the Evaluate's later attempt; or the reader of that reader is sent to
    the Host with an edge to a run it never admitted, which refuses the whole submission."""
    from feedbax.jobs import JobService

    with _demand(tmp_path, inline_host, monkeypatch) as session:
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
    inline_host, tmp_path, monkeypatch,
):
    """Caught: deciding what an Evaluate makes for its readers, or whether it must run again for them, calls the Host
    more often than reusing it would, or as often as the rest of the project or the Evaluate's history."""
    def calls(name: str, **sizes) -> Counter[str]:
        return _reader_admission_calls(tmp_path / name, monkeypatch, inline_host, **sizes)

    base = calls("kept", kept=True)
    assert calls("not-kept", kept=False) == base, base
    assert calls("rest", kept=False, others=2) == base
    assert calls("history", kept=False, earlier=4) == base

