"""The journey's machine leg: rows run on a machine of the local venue provider and collected here, then checked as
every journey row is, against the reference run on one Host."""

from contextlib import ExitStack

import pytest

from feedbax.contracts.effective_success import Product
from feedbax.contracts.jobs import JobStatus
from feedbax.job_requests import JobConflict
from feedbax.orchestration.venue_history import RESULT_CHANGED_HERE
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.ssh_store import SSHStoreConnection
from feedbax.web.services.remote_runs import remote_facts, remote_project_attempts

from tests.support.journey import Journey, check
from tests.support.journey_machines import Machines
from tests.support.journey_rows import FRESH, PEEK, ROW, _apply, resume, run_until
from tests.support.held import held_attempts
from tests.support.publication_gate import publication_gate

pytest_plugins = ["tests.support.journey_rows"]

pytestmark = [pytest.mark.real_process(
    "A real venue Host on a loopback machine runs the rows and this Mac collects them into the project's Store."
), pytest.mark.workers]


@pytest.fixture
def machines(tmp_path):
    def open_for(journey: Journey, stack: ExitStack) -> Machines:
        return Machines(journey, tmp_path / "machines", stack)

    return open_for


def test_a_collected_evaluate_supplies_a_reader_added_later(workspace, reference, machines):
    """Mistake: a reader added after an Evaluate that ran on a machine and was collected cannot read its not-kept
    field, because this Host has no job row for the Evaluate (L9)."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train", "train_b")
        machines(journey, stack).delegate("conditions")
        journey.run()
        journey.edit(PEEK)
        journey.run()
        check(journey, reference)


def test_a_train_stopped_on_a_machine_is_collected_and_finished_here(workspace, reference, machines):
    """Mistake: a Train stopped by Run Until on a machine and collected cannot be continued or reused here."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train")
        machines(journey, stack).delegate("train_c", until=1)
        check(journey, reference)


@pytest.mark.parametrize("new_home", [False, True], ids=["here", "new Host home"])
def test_a_train_stopped_on_a_machine_and_collected_is_resumed_here(workspace, reference, machines, new_home):
    """Mistake: a Train stopped by Run Until on a machine and collected is not continued here from its checkpoint,
    also once the project is served by a new Host home, or its continuation cannot read what the collection took
    ([issue:613d149])."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train")
        (attempt,) = machines(journey, stack).delegate("train_c", until=1)
        if new_home:
            journey.new_home()
        resume(journey)
        assert [job for job in journey.jobs() if job["continues"] == attempt], "Resume continues the attempt"
        check(journey, reference)


def test_a_resume_on_a_machine_that_fails_before_publishing_leaves_its_attempt_resumable(workspace, tmp_path):
    """Mistake: a Resume on a machine that failed before it published anything still counts as continuing its
    attempt, which then cannot be resumed again on a machine ([issue:ce1aca2])."""
    gate = tmp_path / "gate"
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train")
        owner = Machines(journey, tmp_path / "machines", stack, host_environment=publication_gate(gate))
        (attempt,) = owner.delegate("train_c", until=1)
        (gate / "fail-unpublished").touch()
        (failed,) = owner.ended(owner.approve("train_c", continues=attempt))
        assert failed != attempt
        owner.quote("train_c", continues=attempt)


def test_a_train_stopped_on_a_machine_then_run_here_shows_its_result_and_its_record_ends(workspace, machines):
    """Mistake: a Train stopped on a machine and collected, then run again here to a result, still shows the
    machine's attempt as held, which offers its Resume, and the record of it never ends ([issue:c670e5f])."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train")
        owner = machines(journey, stack)
        (attempt,) = owner.delegate("train_c", until=1)
        assert attempt in {held.attempt["id"] for held in held_attempts((owner.driver.root,))}
        journey.run("train_c", again=True)
        reviewed, (key,) = owner.keys("train_c")
        view = owner.plans.read(journey.folder.name, revision=reviewed.revision)
        assert view.history[key].status == JobStatus.SUCCEEDED, view.history[key]
        assert attempt not in {job.job_id for job in view.attempts_by_run[key]}
        owner.owner.observe(owner.local)
        assert attempt not in {held.attempt["id"] for held in held_attempts((owner.driver.root,))}


def test_a_train_stopped_here_then_on_a_machine_is_resumed_from_the_machine(workspace, reference, machines):
    """Mistake: a Train stopped here by Run Until, then delegated and stopped on a machine, is resumed here from the
    older attempt here rather than the newer one collected ([issue:ce1aca2])."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        run_until(journey)
        (attempt,) = machines(journey, stack).delegate("train_c", until=1)
        resume(journey)
        assert journey.jobs()[-1]["continues"] == attempt, "Resume continues the collected attempt"
        check(journey, reference)


def test_a_row_run_again_on_a_machine_is_collected_beside_its_result_here(workspace, reference, machines):
    """Mistake: a later attempt made on a machine, whose Store lacks the result here, publishes with nothing to
    supersede and is refused or misread when it is collected ([issue:567d2ec#39], section 2)."""
    journey = workspace(())
    with ExitStack() as stack:
        machines(journey, stack).open("conditions", row=ROW.partition("@")[2])
        check(journey, reference)


def test_a_row_run_again_here_after_its_machine_was_approved_is_collected_beside_it_once(
    workspace, reference, machines,
):
    """Mistake: a row run again here after its machine was given the result it supersedes is never collected, and its
    collection is retried without end, or the machine's attempt replaces the newer result here."""
    journey = workspace(())
    with ExitStack() as stack:
        owner = machines(journey, stack)
        reviewed, (key,) = owner.keys("conditions", row=ROW.partition("@")[2])
        request = next(run.request_id for run in reviewed.plan.runs if run.key == key)
        session = owner.start("conditions", row=key.row)
        journey.run(ROW, again=True)
        here = SuccessView(journey.store).authored_ref(request)
        (attempt,) = owner.collect(session)
        view = SuccessView(journey.store)
        assert view.authored_ref(request) == here, "the result here stays"
        assert view.attempt_ref(attempt) is not None, "the machine's attempt is held beside it"
        (shown,) = [job for job in remote_project_attempts(
                        remote_facts(owner.owner.state(), held_attempts(owner.owner.controllers)), reviewed,
                    )
                    if job.job_id == attempt]
        assert shown.reason == RESULT_CHANGED_HERE["message"], "the row says why its machine's result is not current"
        check(journey, reference)


def test_a_row_run_again_on_a_machine_ships_nothing_of_its_result_here(workspace, reference, machines, monkeypatch):
    """Mistake: a delegated row's result here is sent to the machine, its kept outputs whole, though the machine
    reads none of it; or the machine's attempt does not supersede that result once collected."""
    pushed = []
    copy = SSHStoreConnection.copy_objects

    def recorded(self, source, destination, objects, *, pull):
        if not pull:
            pushed.extend(ref.sha256 for ref in objects)
        return copy(self, source, destination, objects, pull=pull)

    monkeypatch.setattr(SSHStoreConnection, "copy_objects", recorded)
    journey = workspace(())
    with ExitStack() as stack:
        owner = machines(journey, stack)
        reviewed, (key,) = owner.keys("conditions", row=ROW.partition("@")[2])
        request = next(run.request_id for run in reviewed.plan.runs if run.key == key)
        view = SuccessView(journey.store)
        here = view.authored_ref(request)
        kept = {
            ref.sha256 for members in view.read_receipt(here).products.values() for product in members
            if isinstance(product, Product) for ref in success_content_objects(journey.store, product)
        }
        assert kept, "the row keeps an output"
        (attempt,) = owner.collect(owner.start("conditions", row=key.row))
        assert pushed, "the delegation shipped its upstream results"
        assert not kept & set(pushed) and here.sha256 not in pushed, "nothing of the result here is shipped"
        view = SuccessView(journey.store)
        current = view.authored_ref(request)
        assert current == view.attempt_ref(attempt) and view.read_receipt(current).supersedes == here


def test_a_row_whose_upstream_was_retired_is_refused_before_a_machine_opens(workspace, reference, machines):
    """Mistake: a machine is opened, and paid for, for an Evaluate whose upstream Synthesize this Mac no longer has a
    result of and a machine cannot run."""
    journey = workspace(())
    with ExitStack() as stack:
        listed = journey.succeeds("result", "outputs", "synthesize", "synth_eval", "synth_read")
        requests = sorted({result["request_id"] for result in listed["results"]})
        _apply(journey, ("store", "retire", ".", *[item for request in requests for item in ("--request", request)]),
               "--reason", "journey")
        owner = machines(journey, stack)
        with pytest.raises(JobConflict, match="cannot run the selection"):
            owner.quote("synth_eval")
        assert owner.provider.opened == 0


def test_a_train_finalizing_on_a_machine_is_collected_after_a_restart(workspace, reference, machines):
    """Mistake: the Service is restarted while a Train stopped by Run Until finalizes on its machine, and the attempt
    is never collected, so Resume here starts over ([issue:736ba73])."""
    journey = workspace((FRESH,))
    with ExitStack() as stack:
        journey.run("train")
        owner = machines(journey, stack)
        session = owner.approve("train_c", until=1)
        owner.finalizing(session)
        owner.restart()
        (attempt,) = owner.collect(session)
        assert journey.store.read_ref(f"jobs/{attempt}") is not None, "the attempt's checkpoints are held here"
        resume(journey)
        assert [job for job in journey.jobs() if job["continues"] == attempt], "Resume continues the attempt"
        check(journey, reference)
