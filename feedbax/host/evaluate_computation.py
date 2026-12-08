"""Computation evidence for ordinary and Train-hosted Evaluate calls.

An Evaluate of one checkpoint is one mapped call (`feedbax.mapped_call`): its record has one start and program per
block that ran, named by the block's elements, and one per reduction, whose start is identified by the blocks it
reads. Blocks are recorded before reductions, so the output prefix names the first blocks.
"""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from feedbax.contracts.code_validity import ComputationUnavailable
from feedbax.contracts.computation_validity import (
    ComputationStart, ComputationTrace, EvaluateLeaf, EvaluateOutput, EvaluatePrefix, ProgramIdentity,
)
from feedbax.contracts.live_evaluate import (
    EVALUATE_DRIVER, EVALUATE_PREFIX_STEPS, block_slot, reduction_slot, slot_block,
)

if TYPE_CHECKING:
    import jax

    from feedbax.mapped_call import Block, Prepared

HOST_CALLBACKS = frozenset({"xla_ffi_python_cpu_callback", "xla_ffi_python_gpu_callback"})
"""The targets of host callbacks; one that returns no arrays, such as `feedbax.progress.step`, is output-free, and one
that returns arrays stays unidentified."""

_programs: WeakKeyDictionary[jax.stages.Lowered, ProgramIdentity] = WeakKeyDictionary()
_SHARED_CALLS = frozenset({"environment", "output_free"})


def lowered_program(lowered: jax.stages.Lowered) -> ProgramIdentity:
    """A lowered program's identity, its host callbacks recorded as output-free; its slot and specialization are those
    of the first block that runs it until a block's are given."""
    import jax

    from feedbax.validity.computation import argument_signature, capture_program, custom_calls

    if (program := _programs.get(lowered)) is None:
        program = _programs[lowered] = capture_program(
            lowered, slot="/", specialization=argument_signature(jax.tree.leaves(lowered.args_info)),
            execution_platform=jax.default_backend(),
            output_free_calls=frozenset(
                index for index, (target, returns) in enumerate(custom_calls(lowered))
                if target in HOST_CALLBACKS and not returns
            ),
        )
    return program


class RolloutExecutables:
    """Share compatible compiled programs within one delivery."""

    def __init__(self):
        self._by_program: dict[tuple, jax.stages.Compiled] = {}

    def compile(self, lowered: jax.stages.Lowered) -> jax.stages.Compiled:
        """Compile a program, or reuse an equal one's executable when every foreign call it makes is an environment
        call or output-free."""
        program = lowered_program(lowered)
        if not all(foreign.kind in _SHARED_CALLS for foreign in program.execution.calls):
            return lowered.compile()
        key = program.execution.sha256, lowered.in_tree, lowered.out_tree
        if (executable := self._by_program.get(key)) is None:
            self._by_program[key] = executable = lowered.compile()
        return executable


class EvaluationComputation:
    def __init__(self):
        self.unavailable: str | None = None
        self._blocks: list[tuple[ComputationStart, ProgramIdentity] | str] = []
        self._reductions: list[tuple[ComputationStart, ProgramIdentity] | str] = []
        self.output_layout: tuple[EvaluateLeaf, ...] = ()
        self.outputs: list[EvaluateOutput] = []

    def observe(self, coordinate: int | None, block: Block, static: Any) -> None:
        """Record a block of the checkpoint at `coordinate`, and its outputs when it ran; `static` is what identifies
        its arguments besides their arrays, or why they cannot be recorded."""
        from feedbax.validity.computation import UnrecordableArguments, capture_arguments

        slot = block_slot(coordinate, block.elements)
        try:
            if isinstance(static, UnrecordableArguments):
                raise static
            arguments = capture_arguments(block.operands, static=static)
        except UnrecordableArguments as error:
            self._unrecorded(self._blocks, slot, str(error))
            return
        program = lowered_program(block.lowered).model_copy(update={"slot": slot, "specialization": arguments.signature})
        self._blocks.append((ComputationStart(slot=slot, arguments=arguments), program))
        if block.outputs is not None:
            self.observe_output(slot, block.outputs)

    def observe_reductions(self, coordinate: int | None, prepared: Prepared, reads: tuple[str, ...]) -> None:
        """Record the reductions of a checkpoint's call, whose arguments are the outputs of the blocks `reads`."""
        import jax

        from feedbax.validity.computation import argument_signature, capture_arguments

        for name, lowered in prepared.reductions.items():
            slot = reduction_slot(coordinate, name)
            arguments = capture_arguments((), static={"output": name, "reads": list(reads)})
            program = lowered_program(lowered).model_copy(update={
                "slot": slot, "specialization": argument_signature(jax.tree.leaves(lowered.args_info)),
            })
            self._reductions.append((ComputationStart(slot=slot, arguments=arguments), program))

    def observe_output(self, slot: str, outputs: Any) -> None:
        if self.unavailable is not None or len(self.outputs) == EVALUATE_PREFIX_STEPS:
            return
        import jax
        import numpy as np

        from feedbax.validity.computation import _array_bytes, _array_payload

        layout, digests = [], []
        for path, value in jax.tree.leaves_with_path(outputs):
            array = np.asarray(_array_payload(value))
            layout.append(EvaluateLeaf(path=jax.tree_util.keystr(path), dtype=str(value.dtype), shape=array.shape))
            if array.dtype == np.dtype("bool"):
                array = np.not_equal(array, False)
            digests.append(sha256(_array_bytes(array)).hexdigest())
        self._record_outputs(tuple(layout), (EvaluateOutput(slot=slot, leaf_sha256=tuple(digests)),))

    def _unrecorded(self, into: list, slot: str, detail: str) -> None:
        into.append(slot)
        if self.unavailable is None:
            self.unavailable = detail

    def _record_outputs(self, layout: tuple[EvaluateLeaf, ...], outputs: tuple[EvaluateOutput, ...]) -> None:
        retained = outputs[:EVALUATE_PREFIX_STEPS - len(self.outputs)]
        if not retained:
            return
        if self.outputs and layout != self.output_layout:
            raise ValueError("Evaluate prefix slots have different output layouts")
        self.output_layout = layout
        self.outputs.extend(retained)

    def inherit(self, computation: ComputationTrace | ComputationUnavailable) -> None:
        if isinstance(computation, ComputationUnavailable):
            for slot in computation.slots:
                self._unrecorded(
                    self._blocks if slot_block(slot) is not None else self._reductions, slot,
                    computation.detail or "An inherited rollout has unrecordable arguments",
                )
            return
        for start, program in zip(computation.starts, computation.programs, strict=True):
            (self._blocks if slot_block(start.slot) is not None else self._reductions).append((start, program))
        if isinstance(computation.prefix, EvaluatePrefix):
            self._record_outputs(computation.prefix.layout, computation.prefix.outputs)

    def snapshot(self) -> ComputationTrace | ComputationUnavailable | None:
        recorded = [*self._blocks, *self._reductions]
        if not recorded:
            return None
        if self.unavailable is not None:
            slots = tuple(item if isinstance(item, str) else item[0].slot for item in recorded)
            return ComputationUnavailable(
                driver=EVALUATE_DRIVER, completed_steps=len(slots), slots=slots, detail=self.unavailable,
            )
        starts = tuple(start for start, _ in recorded)
        outputs = []
        for start, output in zip(starts, self.outputs):
            if start.slot != output.slot:
                break
            outputs.append(output)
        return ComputationTrace(
            driver=EVALUATE_DRIVER, starts=starts, programs=tuple(program for _, program in recorded),
            completed_steps=len(starts),
            prefix=EvaluatePrefix(layout=self.output_layout, outputs=tuple(outputs)) if outputs else None,
        )
