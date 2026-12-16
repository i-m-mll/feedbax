"""A job runs several operations in one process: each hands its outputs to its readers in memory, and the results
equal those of the same operations run one job each, with every value read back from the Store."""

from contextlib import contextmanager

import numpy as np
import pytest

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import BoundMember, Products
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.light_jobs import validate_light_request
from feedbax.host.light_worker import Failed, JobStep, Made, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView
from tests.support.held_outputs import READER, _definition, _session
from tests.support.project_report_plan import report_project



def _chain() -> dict:
    """An Evaluate whose states an Analyze aligns, summarizes and spreads, every output kept, and a figure of the
    summary."""
    definition = _definition(True, chain=True)
    report = report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["operations"][READER]["keep"] = True
    analysis["views"] = report["documents"]["velocity-analysis"]["payload"]["views"]
    figure = report["documents"]["velocity-figure"]
    del figure["payload"]["layers"]["bounds"]["select"]
    definition["documents"]["velocity-figure"] = figure
    return definition


def _digests(products: Products) -> dict[str, tuple[str, ...]]:
    return {name: tuple(product.content.sha256 for product in items) for name, items in products.items()}


def _steps(view: SuccessView, receipts) -> list[JobStep]:
    """A job of the requests of ``receipts``, each bound to the inputs its receipt names."""
    steps = []
    for receipt in receipts:
        decoded = view.read_request(receipt.request)
        _, operation = validate_light_request(decoded, registry=light_worker.operation_application())
        steps.append(JobStep(decoded, operation, receipt.inputs, dict.fromkeys(receipt.products, True)))
    return steps


def _no_scratch():
    raise AssertionError("Every output of this job is kept.")


def test_a_job_hands_its_operations_over_in_memory_with_the_digests_of_one_job_each(inline_host, tmp_path, monkeypatch):
    """Caught: a value handed over in memory that differs from the same value read back from the Store, a figure
    drawn from memory unlike one drawn from stored data, or an operation of the job that reads another's output from
    the Store."""
    with _session(tmp_path, inline_host, monkeypatch, "fused", definition=_chain()) as session:
        jobs = session.submit("each")
        assert {job["state"] for job in jobs.values()} == {"succeeded"}
        view = SuccessView(session.store)
        receipts = [
            view.read_receipt(view.attempt_ref(job["id"])) for request, job in jobs.items()
            if request.startswith(("analyze:", "render:"))
        ]
        assert len(receipts) == 4
        opened = []
        open_input = light_worker._open_input

        def counted(store, member, stack, held=None):
            opened.append(view.read_receipt(member.selection.receipt).request.id)
            return open_input(store, member, stack, held)

        monkeypatch.setattr(light_worker, "_open_input", counted)
        outcomes = run_job(session.store, _steps(view, reversed(receipts)), "fused", scratch=_no_scratch)

    assert {request: _digests(outcome.products) for request, outcome in outcomes.items() if isinstance(outcome, Made)} == {
        receipt.request.id: _digests(receipt.products) for receipt in receipts
    }
    assert opened and all(request.startswith("evaluate:") for request in opened), opened


def test_a_failed_operation_fails_its_readers_and_the_rest_of_the_job_is_answered(
    inline_host, tmp_path, monkeypatch,
):
    """Caught: a failure that ends the whole job, or a reader of a failed operation answered from nothing."""
    with _session(tmp_path, inline_host, monkeypatch, "partial", definition=_chain()) as session:
        jobs = session.submit("each")
        view = SuccessView(session.store)
        receipts = {
            request: view.read_receipt(view.attempt_ref(job["id"])) for request, job in jobs.items()
            if request.startswith(("analyze:", "render:"))
        }
        steps = _steps(view, receipts.values())
        run_operation = light_worker.run_operation

        def summary_fails(operation, parameters, *args, **kwargs):
            if getattr(parameters, "variable", None) == "parallel_velocity":
                raise light_worker.CannotRun("/inputs/dataset", "Failing on purpose.")
            return run_operation(operation, parameters, *args, **kwargs)

        monkeypatch.setattr(light_worker, "run_operation", summary_fails)
        outcomes = run_job(session.store, steps, "partial", scratch=_no_scratch)

    made = {request: _digests(outcome.products) for request, outcome in outcomes.items() if isinstance(outcome, Made)}
    (align,) = made
    assert made == {align: _digests(receipts[align].products)}
    assert len(outcomes) == 4 and {
        outcome.error["message"] for outcome in outcomes.values() if isinstance(outcome, Failed)
    } == {"Failing on purpose."}


@contextmanager
def _granting_least(monkeypatch):
    """Every claim of a job is granted only its least."""
    claims = []

    def claim(need, least, **_):
        claims.append((need, least))
        return memory.Grant(least)

    monkeypatch.setattr(memory, "claim", claim)
    yield claims


def _replicated(count: int) -> Dataset:
    rng = np.random.default_rng(0)
    return Dataset.from_arrays(
        {"speed": Variable(rng.normal(size=(count, 3, 5)), ("replicate", "trial", "time"), units="m/s")},
        coords={
            "replicate": Variable(np.asarray([f"r{index}" for index in range(count)]), ("replicate",)),
            "time": Variable(np.linspace(0.0, 1.0, 5), ("time",)),
        },
        schema_id="tests.speed",
    )


def _summarize(request: str, source: ProductRef, variable: str, over: list[str]) -> DecodedRequest:
    settings = light_worker.operation_application().operations.resolve("feedbax.summarize").value.parameter_model
    params = settings.model_validate({"variable": variable, "over": over, "ddof": 1}).model_dump(mode="json")
    return DecodedRequest("analyze", AnalysisRequestSpec(analysis_type="feedbax.summarize", params=params), {
        "dataset": (InputMember(reference=source),),
    }, request)


@pytest.mark.parametrize(("over", "blocks"), [(["trial"], 4), (["replicate", "trial"], 1)])
def test_a_job_that_does_not_fit_runs_in_blocks_of_replicates_only_where_it_maps_them(
    tmp_path, monkeypatch, over, blocks,
):
    """Caught: a job cut into blocks that gives other results than run whole, or one cut along replicates that an
    operation reads across."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    stored = publish_dataset(store, _replicated(4))
    edge = BoundMember(key=ALONE_KEY, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}), descriptor={"descriptor_sha256": stored.descriptor_sha256})
    first, second = (f"analyze:{digit * 64}" for digit in "12")
    states = ProductRef(request_id=f"evaluate:{'0' * 64}", role="states")
    registry = light_worker.operation_application()
    summarize = registry.operations.resolve("feedbax.summarize")
    steps = [
        JobStep(_summarize(second, ProductRef(request_id=first, role="summary"), "mean", ["time"]), summarize, {}, {"summary": True}),
        JobStep(_summarize(first, states, "speed", over), summarize, {"dataset": (edge,)}, {"summary": None}),
    ]
    ran = []
    run_operation = light_worker.run_operation

    def counted(*args, **kwargs):
        ran.append(args[0].key)
        return run_operation(*args, **kwargs)

    monkeypatch.setattr(light_worker, "run_operation", counted)
    whole = run_job(store, steps, "whole", scratch=_no_scratch)
    assert len(ran) == 2
    with _granting_least(monkeypatch) as claims:
        cut = run_job(store, steps, "cut", scratch=_no_scratch)
    ((need, least),) = claims
    assert len(ran) == 2 + 2 * blocks and (least < need) == (blocks > 1)
    assert set(whole) == set(cut) == {second}
    assert _digests(cut[second].products) == _digests(whole[second].products)
