"""Drive managed Train blocks and their committed checkpoint boundaries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from feedbax.contracts.method_checkpoint import MethodCheckpointClock

if TYPE_CHECKING:
    from feedbax.contracts.request_specs import TrainContinuation


TRAIN_PREFIX_UPDATES = 5
TRAIN_DRIVER_REVISION = 0x63ED7A6B11FA4


def carries_method_state(continuation: TrainContinuation | None, *, resume: bool) -> bool:
    return resume or (continuation is not None and continuation.state == "preserve")


def train_start_clock(
    seed: int, *, source: MethodCheckpointClock | None, resume: bool, continuation: TrainContinuation | None,
) -> MethodCheckpointClock:
    if resume:
        if source is None:
            raise ValueError("Resume requires the exact prior Train clock")
        return source
    if continuation is None:
        return MethodCheckpointClock(completed_updates=0, segment_start=0, schedule_origin=0, seed=seed)
    if source is None or source.completed_updates != continuation.source_completed_updates:
        raise ValueError("/checkpoint_initialization/source_completed_updates: bound predecessor differs.")
    completed = source.completed_updates
    return MethodCheckpointClock(
        completed_updates=completed, segment_start=completed,
        schedule_origin=source.schedule_origin if continuation.schedule == "continue" else completed,
        seed=source.seed if continuation.rng == "carry" else seed,
    )


@dataclass(frozen=True)
class TrainBlock:
    completed: int
    count: int
    limit: int
    checkpoint: bool


@dataclass(frozen=True)
class TrainSchedule:
    start: int
    target: int
    segment_start: int
    checkpoints: tuple[int, ...]
    """The updates the run saves, in order; its last is ``target``."""

    @property
    def prefix_end(self) -> int:
        return min(self.start + TRAIN_PREFIX_UPDATES, self.target)

    def blocks(self, *, end: int | None = None) -> Iterator[TrainBlock]:
        """Yield the blocks of a successful segment from its actual start."""
        end = self.target if end is None else end
        if not self.segment_start <= self.start <= end <= self.target:
            raise ValueError("Train block coordinates do not follow the segment schedule")
        completed = self.start
        saved = iter(update for update in self.checkpoints if completed < update < self.target)
        checkpoint = next(saved, self.target)
        while completed < end:
            count = min(16, checkpoint - completed)
            limit = min(count, end - completed)
            yield TrainBlock(completed, count, limit, completed + limit == checkpoint)
            completed += limit
            if completed == checkpoint:
                checkpoint = next(saved, self.target)


class CommittedBlock[State](Protocol):
    @property
    def state(self) -> State: ...

    @property
    def completed(self) -> int: ...

    @property
    def rejected(self) -> bool: ...


@dataclass(frozen=True)
class TrainProgress[State]:
    state: State
    completed: int
    stopped: bool
    rejected: bool


def drive_train[State, Block: CommittedBlock](
    schedule: TrainSchedule, state: State, *,
    step: Callable[[State, TrainBlock], Block],
    record: Callable[[TrainBlock, Block], None],
    checkpoint: Callable[[bool], None],
    should_stop: Callable[[], bool],
    end: int | None = None,
) -> TrainProgress[State]:
    """Commit the accepted prefix of each block before exposing its checkpoint.

    An ``end`` before the schedule's target stops there as a stop does: it saves a checkpoint at ``end``.
    """
    completed = schedule.start
    last_checkpoint = None
    for block in schedule.blocks(end=end):
        if completed > schedule.start and should_stop():
            if completed != last_checkpoint:
                checkpoint(True)
            return TrainProgress(state, completed, stopped=True, rejected=False)

        result = step(state, block)
        state, completed = result.state, result.completed
        if not block.completed <= completed <= block.completed + block.limit:
            raise ValueError("Train block committed updates outside its scheduled span")
        record(block, result)
        stopped = completed < schedule.target and should_stop()
        if not (result.rejected or stopped) and completed != block.completed + block.limit:
            raise ValueError("Train block accepted fewer updates without recording an interruption")
        if completed > block.completed and (block.checkpoint or stopped or result.rejected):
            checkpoint(completed == schedule.target or stopped or result.rejected)
            last_checkpoint = completed
        if stopped or result.rejected:
            return TrainProgress(state, completed, stopped, result.rejected)

    end = schedule.target if end is None else end
    if completed != end:
        raise ValueError("Train finished at a different coordinate from its scheduled end")
    if end < schedule.target:
        if completed != last_checkpoint:
            checkpoint(True)
        return TrainProgress(state, completed, stopped=True, rejected=False)
    return TrainProgress(state, completed, stopped=False, rejected=False)
