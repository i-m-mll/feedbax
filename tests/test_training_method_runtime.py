"""Behavior of compiled replica training blocks and the explicit schedule clock."""

from hashlib import sha256
from itertools import product
import json

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from pydantic import BaseModel

from feedbax.contracts.request_specs import TrainContinuation
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.runtime.graph import Graph
from feedbax.training.method_runtime import TrainingLoop, initialize_method, replica_value, stack_replicas
from feedbax.training.methods import TrainingMethodRegistry, TrainingState, register_training_method, training_method
from feedbax.training.optimizers import OPTIMIZERS, build_step_optimizer
from feedbax.training.train_driver import (
    TRAIN_DRIVER_REVISION, TrainSchedule, carries_method_state, drive_train, train_start_clock,
)


class _Settings(BaseModel):
    reject_step: int


def _init(settings: _Settings, model, key):
    return TrainingState(model, {"price": jnp.asarray(0.0), "memory": key, "reject": jnp.array(False)})


@training_method(settings=_Settings, init=_init)
def _update(state, ctx):
    extra = state.extra
    reject = (ctx.step == ctx.settings.reject_step) & extra["reject"]
    candidate = {
        **extra,
        "price": jnp.where(reject, jnp.nan, extra["price"] + 1),
        "memory": jr.fold_in(extra["memory"], ctx.step),
    }
    samples = jr.uniform(ctx.key, (2,))
    return TrainingState(state.model, candidate), {"sample": samples}


def test_replica_failure_keeps_the_same_committed_prefix_after_resume():
    registry = TrainingMethodRegistry("training method")
    register_training_method(
        registry, _update, callable_declaration(_update), key="witness.update",
        source=DistributionSource("witness", "example-witness", "1.0"),
    )
    method = registry.resolve("witness.update")
    settings = _Settings(reject_step=2)
    replicas = ("west", "east")
    models = (Graph(), Graph())
    initial = initialize_method(method, settings, models=models, seed=17, replica_ids=replicas)
    rejected = replica_value(initial, 1)
    state = stack_replicas([
        replica_value(initial, 0),
        TrainingState(rejected.model, {**rejected.extra, "reject": jnp.array(True)}),
    ])

    def loop(ids):
        return TrainingLoop(method, settings, execution=None, objective=None, batch_size=1, seed=17, replica_ids=ids)

    executor = loop(replicas)
    full = executor.run_block(state, completed=0, count=5)
    assert full.rejected and full.completed == 2
    np.testing.assert_array_equal(full.state.extra["price"], [2.0, 2.0])
    assert full.metrics["sample"].shape == (2, 2, 2)
    assert not np.array_equal(full.metrics["sample"][:, 0], full.metrics["sample"][:, 1])

    prefix = executor.run_block(state, completed=0, count=1)
    resumed = loop(replicas).run_block(prefix.state, completed=prefix.completed, count=4)
    assert resumed.rejected and resumed.completed == full.completed
    np.testing.assert_array_equal(resumed.state.extra["price"], full.state.extra["price"])
    np.testing.assert_array_equal(jr.key_data(resumed.state.extra["memory"]), jr.key_data(full.state.extra["memory"]))
    np.testing.assert_array_equal(resumed.metrics["sample"], full.metrics["sample"][1:])

    reversed_ids = replicas[::-1]
    reordered = loop(reversed_ids).run_block(
        stack_replicas([replica_value(state, 1), replica_value(state, 0)]), completed=0, count=3,
    )
    np.testing.assert_array_equal(reordered.metrics["sample"][:, 0], full.metrics["sample"][:, 1])


def test_optimizer_rate_follows_explicit_step_after_clock_reset():
    optimizer = build_step_optimizer(OPTIMIZERS["sgd"].model.model_validate({
        "learning_rate": {"type": "cosine_decay_schedule", "init_value": 0.25, "decay_steps": 4},
    }))
    gradient = jnp.asarray(1.0, dtype=jnp.float32)
    restart = optimizer.init(jnp.zeros_like(gradient))

    @jax.jit
    def step(state, index):
        return optimizer.update(gradient, state, schedule_step=index)

    terminal_update, advanced = step(restart, 4)
    reset_update, _ = step(advanced, 0)
    assert float(terminal_update) == 0.0
    assert float(reset_update) == -0.25


def _transcript_init(settings, model, key):
    return TrainingState(model, jnp.int32(7))


@training_method(settings=_Settings, init=_transcript_init)
def _transcript_step(state, ctx):
    key = jr.key_data(ctx.key)
    proposed = state.extra * jnp.int32(3) + jnp.int32(ctx.step - ctx.start_step) + jnp.int32(key[0] % 19)
    return TrainingState(state.model, proposed), {"key": key, "state": proposed}


def _train_driver_revision():
    registry = TrainingMethodRegistry("training method")
    register_training_method(
        registry, _transcript_step, callable_declaration(_transcript_step), key="witness.transcript",
        source=DistributionSource("witness", "example-witness", "1.0"),
    )
    method = registry.resolve("witness.transcript")
    settings = _Settings(reject_step=999)
    replicas = ("0",)

    def run(clock, target, checkpoints, initial, *, stop_at=None, interval=7):
        saved = tuple(sorted({*range(interval, target, interval), *checkpoints, target}))
        schedule = TrainSchedule(clock.completed_updates, target, clock.segment_start, saved)
        loop = TrainingLoop(
            method, settings, execution=None, objective=None, batch_size=1, seed=clock.seed,
            replica_ids=replicas, start_step=clock.schedule_origin,
        )
        transcript = []
        completed = clock.completed_updates
        state = initial

        def record(block, result):
            nonlocal completed, state
            completed, state = result.completed, result.state
            transcript.append([
                "step", block.completed, block.count, result.metrics["key"].tolist(), result.metrics["state"].tolist(),
            ])

        drive_train(
            schedule, initial,
            step=lambda state, block: loop.run_block(state, completed=block.completed, count=block.count),
            record=record, checkpoint=lambda final: transcript.append(["checkpoint", completed, final, state.extra.tolist()]),
            should_stop=lambda: completed == stop_at,
        )
        return transcript, state, clock.model_copy(update={"completed_updates": completed})

    initial = initialize_method(method, settings, models=(Graph(),), seed=17, replica_ids=replicas)
    fresh = train_start_clock(17, source=None, resume=False, continuation=None)
    plain, _, _ = run(fresh, 9, (), initial, interval=20)
    selected, _, _ = run(fresh, 12, (2, 8), initial)
    stopped, state, clock = run(fresh, 12, (2, 8), initial, stop_at=7)
    resumed_clock = train_start_clock(99, source=clock, resume=True, continuation=None)
    resumed, _, _ = run(resumed_clock, 12, (2, 8), state)
    events = [plain, selected, stopped, resumed]
    for keep, rng, schedule in product(("preserve", "reset"), ("carry", "reset"), ("continue", "restart")):
        continuation = TrainContinuation(
            source_completed_updates=7, state=keep, rng=rng, schedule=schedule,
        )
        chained_clock = train_start_clock(29, source=clock, resume=False, continuation=continuation)
        start = state if carries_method_state(continuation, resume=False) else initial
        chained, _, _ = run(chained_clock, 9, (), start)
        events.append(chained)

    digest = sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()
    return int(digest[:13], 16)


def test_train_driver_transcript_guards_revision():
    assert TRAIN_DRIVER_REVISION == _train_driver_revision()


def test_a_train_driven_to_an_end_saves_it_and_resumes_into_the_uninterrupted_run():
    registry = TrainingMethodRegistry("training method")
    register_training_method(
        registry, _transcript_step, callable_declaration(_transcript_step), key="witness.transcript",
        source=DistributionSource("witness", "example-witness", "1.0"),
    )
    method = registry.resolve("witness.transcript")
    settings = _Settings(reject_step=999)

    def drive(clock, state, *, end=None):
        schedule = TrainSchedule(clock.completed_updates, 12, clock.segment_start, (8, 12))
        loop = TrainingLoop(
            method, settings, execution=None, objective=None, batch_size=1, seed=clock.seed,
            replica_ids=("0",), start_step=clock.schedule_origin,
        )
        states, saved = [], []

        def record(block, result):
            states.extend(result.metrics["state"].ravel().tolist())
            counts.add(block.count)

        progress = drive_train(
            schedule, state,
            step=lambda state, block: loop.run_block(
                state, completed=block.completed, count=block.count, limit=block.limit,
            ),
            record=record, checkpoint=lambda final: saved.append(final), should_stop=lambda: False, end=end,
        )
        return progress, states, saved

    counts = set()
    initial = initialize_method(method, settings, models=(Graph(),), seed=17, replica_ids=("0",))
    fresh = train_start_clock(17, source=None, resume=False, continuation=None)
    whole, uninterrupted, _ = drive(fresh, initial)
    compiled, counts = counts, set()
    cut, before, saved = drive(fresh, initial, end=5)
    assert counts <= compiled, "a run to an end compiles a block the uninterrupted run does not"
    assert (cut.completed, cut.stopped, saved) == (5, True, [True])
    resumed = train_start_clock(17, source=fresh.model_copy(update={"completed_updates": 5}), resume=True, continuation=None)
    rest, after, _ = drive(resumed, cut.state, end=12)
    assert (rest.completed, rest.stopped) == (12, False)
    assert before + after == uninterrupted
