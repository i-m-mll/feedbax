"""The mapped-call driver: its product however it is blocked, how it chooses blocks, its compiles, prediction and
progress."""

import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.host.delivery import Delivery, delivering
from tests.support.hang import HANG_SECONDS
from dataclasses import replace

from feedbax.mapped_call import Along, DoesNotFit, MappedCall, Ran, Reduction, Stream, prepare, run, stack

REPLICATES, TRIALS, WIDTH, STEPS = 5, 13, 8, 6


def _rollout(inputs):
    weights, start = inputs["weights"], inputs["start"]

    def step(state, _):
        state = jnp.tanh(weights @ state + inputs["bias"])
        return state, state

    _, states = jax.lax.scan(step, start, None, length=STEPS)
    return {"states": states, "drive": start * 2.0, "cost": jnp.sum(states**2)}


def _inputs():
    generator = np.random.default_rng(0)
    replicas = [{"weights": generator.normal(size=(WIDTH, WIDTH)).astype(np.float32) / WIDTH**0.5,
                 "bias": np.full(WIDTH, 0.1, np.float32)} for _ in range(REPLICATES)]
    return {**stack(replicas, "replicates"),
            "start": Along(generator.normal(size=(TRIALS, WIDTH)).astype(np.float32), ("trials",))}


def _call(blocking=("trials", "replicates")):
    return MappedCall(
        fn=_rollout, inputs=_inputs(), dimensions=("replicates", "trials"), blocking=blocking,
        carries={"drive": frozenset({"trials"})},
        reductions={"mean_cost": Reduction(output="cost", over="trials", fn=jnp.mean)},
    )


def _least(prepared):
    """The fewest bytes the call can add, as a refusal states them."""
    refused = prepared.run(0)
    assert isinstance(refused, DoesNotFit)
    return refused.needed


def _between(prepared, fraction):
    """A limit `fraction` of the way from the call's least to its whole need."""
    least = _least(prepared)
    return int(least + fraction * (prepared.need - least))


def _ran(call, limit) -> Ran:
    result = run(call, limit)
    assert isinstance(result, Ran)
    return result


def _bytes(result: Ran):
    return {name: [leaf.tobytes() for leaf in jax.tree.leaves(tree)]
            for name, tree in {**result.outputs, **result.reductions}.items()}


def test_the_product_is_the_same_unblocked_and_blocked_along_either_dimension_or_both():
    whole = _ran(_call(), 2**40)
    assert whole.block == {"replicates": REPLICATES, "trials": TRIALS}
    inputs = _inputs()
    for replicate in range(REPLICATES):
        for trial in range(TRIALS):
            alone = _rollout({"weights": inputs["weights"].array[replicate], "bias": inputs["bias"],
                              "start": inputs["start"].array[trial]})
            np.testing.assert_allclose(whole.outputs["states"][replicate, trial], alone["states"], atol=1e-6)
    assert whole.outputs["drive"].shape == (TRIALS, WIDTH)
    np.testing.assert_allclose(whole.reductions["mean_cost"], whole.outputs["cost"].mean(axis=1), rtol=1e-6)

    tight = prepare(_call())
    by_trials = _ran(_call(), _between(tight, 0.4))
    by_replicates = _ran(_call(blocking=("replicates",)), _between(prepare(_call(blocking=("replicates",))), 0.4))
    by_both = _ran(_call(), _least(tight))
    assert by_trials.block["trials"] < TRIALS and by_trials.block["replicates"] == REPLICATES
    assert by_replicates.block["replicates"] < REPLICATES and by_replicates.block["trials"] == TRIALS
    assert by_both.block == {"replicates": 2, "trials": 2}
    for blocked in (by_trials, by_replicates, by_both):
        assert _bytes(blocked) == _bytes(whole)


def test_a_streamed_output_is_consumed_block_by_block_and_held_by_neither_product_nor_prediction():
    whole = _ran(_call(), 2**40)
    received = np.full_like(whole.outputs["states"], np.nan)
    blocks = []

    def consume(elements, values):
        blocks.append(elements)
        received[elements["replicates"].start:elements["replicates"].stop,
                 elements["trials"].start:elements["trials"].stop] = values["states"]

    streamed = replace(_call(), stream=Stream(frozenset({"states"}), consume))
    kept, prepared = prepare(_call()), prepare(streamed)
    assert prepared.product_bytes == kept.product_bytes - whole.outputs["states"].nbytes
    least = _least(prepared)
    assert least < _least(kept)
    result = prepared.run(least)
    assert isinstance(result, Ran) and result.block == {"replicates": 2, "trials": 2}
    assert "states" not in result.outputs and len(blocks) == 3 * 7
    np.testing.assert_array_equal(received, whole.outputs["states"])
    assert _bytes(result) == {name: value for name, value in _bytes(whole).items() if name != "states"}


def test_the_first_dimension_in_the_order_is_halved_through_before_the_second():
    prepared = prepare(_call())
    seen = []
    for fraction in (0.9, 0.5, 0.2, 0.1, 0.0):
        result = run(_call(), _between(prepared, fraction))
        assert isinstance(result, Ran)
        seen.append((result.block["trials"], result.block["replicates"]))
    assert all(replicates == REPLICATES for trials, replicates in seen if trials > 2)
    assert seen == sorted(seen, reverse=True) and seen[-1] == (2, 2)


def test_a_dimension_never_blocked_is_never_split_and_a_limit_below_the_least_executes_nothing():
    call = _call(blocking=("trials",))
    prepared = prepare(call)
    executed = []
    refused = prepared.run(_least(prepared) - 1, observe=executed.append)
    assert isinstance(refused, DoesNotFit) and refused.needed > refused.limit
    assert executed == []
    least = prepared.run(refused.needed)
    assert isinstance(least, Ran) and least.block == {"replicates": REPLICATES, "trials": 2}


def test_every_block_runs_one_program_and_nothing_compiles_once_blocks_run():
    lowerings = []

    def listen(event, *_, **__):
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration":
            lowerings.append(event)

    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        for fraction in (0.6, 0.3, 0.0):
            prepared = prepare(_call(blocking=("trials",)))
            limit = _between(prepared, fraction)
            seen = []
            assert isinstance(prepared.run(limit, observe=lambda block: seen.append((block.lowered, len(lowerings)))), Ran)
            assert len(seen) > 1 and len({id(lowered) for lowered, _ in seen}) == 1
            assert {count for _, count in seen} == {len(lowerings)}
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)


def test_a_blocked_call_reports_a_count_of_its_first_blocked_dimension_rising_to_its_total(tmp_path):
    log = tmp_path / "events"
    log.touch()
    delivery = Delivery(
        job_id="job", input=tmp_path / "input", event_log=log, stop_file=tmp_path / "stop", scratch=tmp_path,
        stdout=tmp_path / "out", stderr=tmp_path / "err", frame=tmp_path / "frame.json",
    )
    with delivering(delivery):
        prepared = prepare(_call())
        assert isinstance(prepared.run(_least(prepared)), Ran)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [event["data"]["phase"] for event in events if event["kind"] == "phase"] == ["compiling", "running"]
    counts = [(event["data"]["completed"], event["data"]["total"]) for event in events if event["kind"] == "progress"]
    assert counts[0] == (0, TRIALS) and counts[-1] == (TRIALS, TRIALS)
    assert [completed for completed, _ in counts] == sorted(completed for completed, _ in counts)


_MEASURE = """
import json, sys
import jax.numpy as jnp, numpy as np
from tests.support.hang import HANG_SECONDS
from feedbax.mapped_call import Along, MappedCall, Ran, prepare

def spread(inputs):
    return {"kept": jnp.sort(jnp.sin(jnp.outer(inputs["x"], inputs["y"])), axis=1)[:, :4]}

call = MappedCall(
    fn=spread, dimensions=("trials",), blocking=("trials",),
    inputs={"x": Along(np.linspace(0, 1, 64 * 1024, dtype=np.float32).reshape(64, 1024), ("trials",)),
            "y": np.linspace(0, 1, 1024, dtype=np.float32)},
)
prepared = prepare(call)
result = prepared.run(prepared.need if sys.argv[1] == "whole" else prepared.need // 3)
assert isinstance(result, Ran)
print(json.dumps({"predicted": result.predicted, "measured": result.measured, "block": result.block["trials"]}))
"""


@pytest.mark.real_process("The rise in a process's peak resident memory is clean only in a process that ran nothing else.")
@pytest.mark.parametrize("blocking", ["whole", "blocked"])
def test_the_prediction_is_within_a_tenth_of_the_measured_peak(blocking):
    done = subprocess.run([sys.executable, "-c", _MEASURE, blocking], capture_output=True, text=True, check=True,
                          timeout=HANG_SECONDS)
    measured = json.loads(done.stdout)
    assert (measured["block"] == 64) == (blocking == "whole")
    assert measured["measured"] == pytest.approx(measured["predicted"], rel=0.1), measured
