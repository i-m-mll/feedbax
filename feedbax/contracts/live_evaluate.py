"""Durable delivery records for checkpoint-bound live Evaluate."""

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import Field

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.code_validity import ComputationUnavailable
from feedbax.contracts.computation_validity import ComputationTrace, DriverIdentity, EvaluatePrefix
from feedbax.contracts.dataset import DatasetProductRef
from feedbax.contracts.jobs import JobError, StudioEvaluationCheckpointGap
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.rollout import ResolvedRolloutMember
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer

LIVE_EVALUATE_POINT = "evaluation_point"
EVALUATE_DRIVER = DriverIdentity(name="evaluate.rollout", revision=4154133983889040)
EVALUATE_PREFIX_STEPS = 5


REPLICATE = "replicate"
TRIAL = "trial"
"""The dimensions an Evaluate's calls map over: a Model's replicates, when it has more than one, and its trials."""

_BLOCK = "block"
_REDUCE = "reduce"


def _origin(coordinate: int | None) -> str:
    return "initial" if coordinate is None else str(coordinate)


def block_slot(coordinate: int | None, elements: Mapping[str, range]) -> str:
    """The slot of one call of an Evaluate of the checkpoint at `coordinate`, named by its elements of each dimension."""
    return pointer((
        _origin(coordinate), _BLOCK,
        *(f"{dim}:{elements[dim].start}-{elements[dim].stop}" for dim in sorted(elements)),
    ))


def reduction_slot(coordinate: int | None, name: str) -> str:
    """The slot of the call that reduces the output `name` of all of a checkpoint's calls."""
    return pointer((_origin(coordinate), _REDUCE, name))


def slot_block(slot: str) -> tuple[str, dict[str, range]] | None:
    """The checkpoint and elements a block slot names, or None for a reduction's slot."""
    origin, kind, *parts = slot.split("/")[1:]
    if kind != _BLOCK:
        return None
    elements = {}
    for part in parts:
        dim, _, span = part.partition(":")
        start, _, stop = span.partition("-")
        elements[dim] = range(int(start), int(stop))
    return origin, elements


def block_sizes(computation: ComputationTrace, coordinate: int | None) -> dict[str, int] | None:
    """The elements per block of each dimension with which a recorded Evaluate ran the checkpoint at `coordinate`."""
    for start in computation.starts:
        named = slot_block(start.slot)
        if named is not None and named[0] == _origin(coordinate):
            return {dim: len(elements) for dim, elements in named[1].items()}
    return None


def _tiles(blocks: list[dict[str, range]], sizes: Mapping[str, int]) -> bool:
    """Whether the blocks are every block of one equal size per dimension, the last of each dimension short."""
    if not blocks or any(block.keys() != sizes.keys() for block in blocks):
        return False
    size = {dim: len(blocks[0][dim]) for dim in sizes}
    if any(size[dim] < 1 for dim in sizes):
        return False
    expected = 1
    for dim, total in sizes.items():
        expected *= -(-total // size[dim])
    return len(blocks) == expected and len({tuple(sorted((d, (r.start, r.stop)) for d, r in b.items())) for b in blocks}) \
        == expected and all(
            elements.start % size[dim] == 0 and elements.stop == min(elements.start + size[dim], sizes[dim])
            for block in blocks for dim, elements in block.items()
        )


def require_evaluation_coverage(
    computation: ComputationTrace | ComputationUnavailable | None,
    members: tuple[tuple[int | None, int, int], ...],
) -> None:
    """Require the record of an Evaluate of `members`, each a checkpoint's coordinate, replicates and trials, to name
    calls that cover every replicate and trial of each checkpoint exactly once, and its prefix to have the first
    calls' outputs."""
    if not members and computation is None:
        return
    if computation is not None and computation.driver.name == EVALUATE_DRIVER.name:
        slots = (
            computation.slots if isinstance(computation, ComputationUnavailable)
            else tuple(start.slot for start in computation.starts)
        )
        blocks: dict[str, list[dict[str, range]]] = {}
        for slot in slots:
            if (named := slot_block(slot)) is not None:
                blocks.setdefault(named[0], []).append(named[1])
        covered = computation.completed_steps == len(slots) and blocks.keys() == {
            _origin(coordinate) for coordinate, _, _ in members
        } and all(
            _tiles(blocks[_origin(coordinate)], {TRIAL: trials} | ({REPLICATE: replicates} if replicates > 1 else {}))
            for coordinate, replicates, trials in members
        )
        if covered and isinstance(computation, ComputationUnavailable):
            return
        if covered and (
            tuple(program.slot for program in computation.programs) == slots
            and isinstance(computation.prefix, EvaluatePrefix)
            and len(computation.prefix.outputs) == min(EVALUATE_PREFIX_STEPS, sum(map(len, blocks.values())))
        ):
            return
    raise ValueError("Evaluate computation does not cover its exact checkpoint, replicate and trial slots")


def live_point_scope(evaluation_job_id: str, transaction_id: str) -> str:
    """The scope of a live Evaluate point's staged ref: its states and evidence are named there until the Evaluate job
    ends."""
    return f"evaluate-point:{evaluation_job_id}:{transaction_id}"


class ScoredEvaluationPoint(StrictModel):
    status: Literal["scored"] = "scored"
    states: DatasetProductRef
    member: ResolvedRolloutMember
    objective: Sha256
    total: float = Field(allow_inf_nan=False)
    evidence: ContentObjectRef


class FailedEvaluationPoint(StrictModel):
    status: Literal["failed"] = "failed"
    error: JobError


class LiveEvaluationPoint(StrictModel):
    evaluation_job_id: str
    checkpoint: CheckpointLatestPointer
    result: Annotated[ScoredEvaluationPoint | FailedEvaluationPoint, Field(discriminator="status")]

    @property
    def scope(self) -> str:
        return live_point_scope(self.evaluation_job_id, self.checkpoint.transaction_id)



class BoundLiveEvaluationPoint(LiveEvaluationPoint):
    publication_cursor: int = Field(gt=0)


class SelectedLiveEvaluationPoint(StrictModel):
    point: BoundLiveEvaluationPoint
    producer_job_id: str
    producer_request_id: str
    binding_sha256: Sha256


class LiveEvaluationObservation(StrictModel):
    """The Host-selected evidence for one active Evaluate attempt."""

    lineage: list[str] = Field(min_length=1)
    gaps: tuple[StudioEvaluationCheckpointGap, ...]
    points: tuple[SelectedLiveEvaluationPoint, ...]
