"""Compiled work that repeats over named dimensions, run in as few calls as a memory limit allows.

A `MappedCall` gives a traceable function of one element, the inputs that carry each dimension, and which dimensions
may be split into blocks, in the order they are split. `prepare` maps the function over every dimension with nested
`vmap`s, lowers and compiles it once for every element, and predicts the bytes a call adds from XLA's report on the
compiled program. `Prepared.run` takes the first block sizes that fit a byte limit, halving the first dimension in the
blocking order until it fits and then the next; it compiles each candidate once and checks its own prediction. Every
block of the chosen sizes runs the same program: a short last block is filled by repeating its last element, whose
outputs are dropped. A block holds at least two elements of each dimension (`SMALLEST_BLOCK`): at one, XLA's CPU dot
takes its matrix-vector path in place of the matrix-matrix one, and the numbers change. Each block's outputs are
written into the product's arrays as it finishes.

A declared reduction runs once, in its own call, on the whole product of one output, so it gives the same result
however the call was blocked.

A call may declare outputs that its `Stream` consumes block by block, in the order blocks run, in place of keeping
them in the product: the product holds only the other outputs, and a streamed output adds one block's bytes, never the
whole call's.

A call whose function reports its loop's iterations through `feedbax.progress.step` declares them as `steps`; each
block's iterations then move the fraction done within that block.

Nothing compiles until a call needs its prediction or runs, so a call can be lowered block by block
(`Prepared.blocks`) to record its programs without compiling them.

Bytes a call adds: on a CPU, where the product shares memory with the call, a blocked call adds the whole product and
one block's arguments, outputs and temporaries; an unblocked call's kept outputs are the product. On another device the
product is in host memory and only the call is counted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from feedbax.host import memory, progress
from feedbax.host.memory import Refused, Stopped

if TYPE_CHECKING:
    import jax

COMPILING = "compiling"
SMALLEST_BLOCK = 2


@dataclass(frozen=True)
class Along:
    """An input array whose leading axes carry `dims`, in the order of the call's dimensions."""

    array: Any
    dims: tuple[str, ...]


@dataclass(frozen=True)
class Reduction:
    """`fn` of one output with the dimension `over` as its leading axis, mapped over the output's other dimensions."""

    output: str
    over: str
    fn: Callable[[Any], Any]


@dataclass(frozen=True)
class Stream:
    """Outputs that `consume` receives as each block finishes, with the block's real elements of each dimension and
    those outputs' values for them, and that the product does not keep. An output is passed once for each block of
    the dimensions it carries, with every other streamed output passed for the same block."""

    outputs: frozenset[str]
    consume: Callable[[Mapping[str, range], Mapping[str, Any]], None]


@dataclass(frozen=True)
class MappedCall:
    """`fn` maps one element's inputs to named outputs; it reduces over no dimension that may be blocked.

    `inputs` is a tree whose leaves are arrays, carrying no dimension, or `Along` arrays. `dimensions` orders the axes
    of inputs and outputs. `blocking` names the dimensions that may be split, first split first; the others are never
    split. `carries` names the dimensions each output varies along; an output absent from it carries every dimension,
    and one that carries fewer is returned once along the others. `steps` is the number of loop iterations each call
    reports through `feedbax.progress.step`. `stream` names the outputs consumed per block and not kept.
    """

    fn: Callable[[Any], Mapping[str, Any]]
    inputs: Any
    dimensions: tuple[str, ...]
    blocking: tuple[str, ...] = ()
    carries: Mapping[str, frozenset[str]] = field(default_factory=dict)
    reductions: Mapping[str, Reduction] = field(default_factory=dict)
    steps: int = 0
    stream: Stream | None = None


@dataclass(frozen=True)
class Block:
    """One call: its real elements of each dimension, its program, operands and, once executed, raw outputs.

    The outputs hold the padded elements after the real ones.
    """

    elements: Mapping[str, range]
    lowered: jax.stages.Lowered
    operands: tuple[Any, ...]
    outputs: Mapping[str, Any] | None


@dataclass(frozen=True)
class Ran:
    """The product of the kept outputs, the reductions' results, the elements per block of each dimension, and the bytes the call was
    predicted to add against the rise it made in the process's peak (resident memory, or the device's peak in use)."""

    outputs: Mapping[str, Any]
    reductions: Mapping[str, Any]
    block: Mapping[str, int]
    predicted: int
    measured: int


@dataclass(frozen=True)
class DoesNotFit:
    """The fewest bytes the call can add, against the limit it was given."""

    needed: int
    limit: int


@dataclass(frozen=True)
class _Program:
    lowered: jax.stages.Lowered
    compiled: jax.stages.Compiled
    bytes: int


Compile = Callable[["jax.stages.Lowered"], "jax.stages.Compiled"]


def stack(elements: Sequence[Any], dim: str) -> Any:
    """One input tree from `elements` of equal structure: a leaf that differs between them is stacked along `dim`,
    ahead of any dimension it already carries, and one equal in all of them is kept once."""
    import jax
    import numpy as np

    flats = [jax.tree.flatten(element, is_leaf=_is_along) for element in elements]
    structure = flats[0][1]
    if any(other != structure for _, other in flats[1:]):
        raise ValueError("Stacked elements must have one structure")
    leaves = []
    for column in zip(*(leaves for leaves, _ in flats)):
        first = column[0]
        arrays = [_array(leaf) for leaf in column]
        if all(array is arrays[0] or np.array_equal(_raw(array), _raw(arrays[0])) for array in arrays[1:]):
            leaves.append(first)
        elif _is_key(arrays[0]):
            leaves.append(Along(jax.numpy.stack(arrays), (dim, *_dims(first))))
        else:
            leaves.append(Along(np.stack([np.asarray(array) for array in arrays]), (dim, *_dims(first))))
    return structure.unflatten(leaves)


def _is_key(value: Any) -> bool:
    import jax

    return jax.dtypes.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key)


def _raw(value: Any) -> Any:
    """An array's values, a key array's as its key data."""
    import jax
    import numpy as np

    return np.asarray(jax.random.key_data(value)) if _is_key(value) else np.asarray(value)


def stack_calls(calls: Sequence[MappedCall], dim: str) -> MappedCall:
    """One call over a new leading dimension `dim`, one element per call, blocked after the calls' own dimensions.

    The calls must differ only in their inputs: the first call's function serves every element, so the second's is
    traced and refused if its program or the arrays it closes over differ. Every output carries `dim`, and a stream
    passes each element's values to its own call's stream.
    """
    first = calls[0]
    if len(calls) > 1 and not _same_function(first, calls[1]):
        raise ValueError("Stacked calls differ in more than their inputs: a call's function closes over its arrays")
    for other in calls[1:]:
        if (other.dimensions, other.blocking, other.carries, other.steps) != (
                first.dimensions, first.blocking, first.carries, first.steps) \
                or other.reductions.keys() != first.reductions.keys() \
                or (other.stream is None) != (first.stream is None) \
                or (other.stream is not None and other.stream.outputs != first.stream.outputs):
            raise ValueError("Stacked calls must declare the same dimensions, outputs and reductions")
    stream = None
    if first.stream is not None:
        streams = [call.stream for call in calls]

        def consume(elements: Mapping[str, range], values: Mapping[str, Any]) -> None:
            import jax

            rest = {name: elements for name, elements in elements.items() if name != dim}
            start = elements[dim].start
            for element in elements[dim]:
                streams[element].consume(rest, jax.tree.map(itemgetter(element - start), values))

        stream = Stream(first.stream.outputs, consume)
    return MappedCall(
        fn=first.fn, inputs=stack([call.inputs for call in calls], dim), dimensions=(dim, *first.dimensions),
        blocking=(*first.blocking, dim), carries={name: dims | {dim} for name, dims in first.carries.items()},
        reductions=first.reductions, steps=first.steps, stream=stream,
    )


def _same_function(first: MappedCall, second: MappedCall) -> bool:
    import jax
    import numpy as np

    def traced(call: MappedCall):
        leaves, structure = jax.tree.flatten(call.inputs, is_leaf=_is_along)
        specs = [jax.ShapeDtypeStruct(_array(leaf).shape[len(_dims(leaf)):], _array(leaf).dtype) for leaf in leaves]
        return jax.make_jaxpr(lambda *values: call.fn(structure.unflatten(values)))(*specs)

    one, two = traced(first), traced(second)
    return str(one.jaxpr) == str(two.jaxpr) and len(one.consts) == len(two.consts) and all(
        np.shape(a) == np.shape(b) and np.array_equal(_raw(a), _raw(b)) for a, b in zip(one.consts, two.consts)
    )


def prepare(call: MappedCall, *, compile: Compile | None = None) -> Prepared:
    return Prepared(call, compile=compile)


def run(
    call: MappedCall, limit: int, *, observe: Callable[[Block], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> Ran | DoesNotFit | Stopped:
    return prepare(call).run(limit, observe=observe, stopped=stopped)


def run_admitted(
    call: MappedCall, *, observe: Callable[[Block], None] | None = None, stopped: Callable[[], bool] | None = None,
) -> Ran | Refused | Stopped:
    return prepare(call).run_admitted(observe=observe, stopped=stopped)


class Prepared:
    """A call lowered for every element, with the bytes it adds whole (`need`) and an estimate of the fewest it can
    add (`least`), every blockable dimension in its smallest blocks. A refusal states the fewest exactly.

    `compile` compiles each lowered program; by default each is compiled on its own.
    """

    def __init__(self, call: MappedCall, *, compile: Compile | None = None) -> None:
        import jax

        self.call = call
        self._compiler = compile or (lambda lowered: lowered.compile())
        leaves, self._structure = jax.tree.flatten(call.inputs, is_leaf=_is_along)
        self._arrays = tuple(_array(leaf) for leaf in leaves)
        self._dims = tuple(_dims(leaf) for leaf in leaves)
        self.sizes = _sizes(call, self._arrays, self._dims)
        element_shapes = jax.eval_shape(
            self._element, *(jax.ShapeDtypeStruct(array.shape[len(dims):], array.dtype)
                             for array, dims in zip(self._arrays, self._dims))
        )
        self._element_shapes = element_shapes
        self.outputs = tuple(element_shapes)
        self.carries = {
            name: tuple(dim for dim in call.dimensions if dim in call.carries.get(name, call.dimensions))
            for name in self.outputs
        }
        self._streamed = call.stream.outputs if call.stream is not None else frozenset()
        _check(call, self.outputs, self.carries, self._streamed)
        mapped = self._element
        for dim in reversed(call.dimensions):
            mapped = jax.vmap(
                mapped, in_axes=tuple(0 if dim in dims else None for dims in self._dims),
                out_axes={name: 0 if dim in self.carries[name] else None for name in self.outputs},
            )
        self._mapped = jax.jit(mapped)
        self._lowerings: dict[tuple[int, ...], jax.stages.Lowered] = {}
        self._programs: dict[tuple[int, ...], _Program] = {}
        self.cpu = jax.default_backend() == "cpu"
        self._product = self.lowered(self.sizes).out_info
        self.kept = tuple(name for name in self.outputs if name not in self._streamed)
        self.reductions = {
            name: jax.jit(_reduction(reduction, self.carries[reduction.output])).lower(self._product[reduction.output])
            for name, reduction in call.reductions.items()
        }
        """Each reduction's program, lowered for the whole product of its output."""
        self._compiled_reductions: dict[str, _Program] = {}
        self.product_bytes = sum(
            spec.size * spec.dtype.itemsize for name in self.kept for spec in jax.tree.leaves(self._product[name])
        )

    @property
    def need(self) -> int:
        return self._whole.bytes

    @property
    def least(self) -> int:
        return self._estimate({**self.sizes, **self._smallest}, self.sizes, self.need)

    @property
    def _whole(self) -> _Program:
        return self._program(self.sizes)

    def lowered(self, sizes: Mapping[str, int]) -> jax.stages.Lowered:
        """The program of a call in blocks of `sizes` elements of each dimension."""
        import jax

        key = tuple(sizes[dim] for dim in self.call.dimensions)
        if key not in self._lowerings:
            specs = (
                jax.ShapeDtypeStruct(
                    tuple(sizes[dim] for dim in dims) + array.shape[len(dims):], array.dtype)
                for array, dims in zip(self._arrays, self._dims)
            )
            self._lowerings[key] = self._mapped.lower(*specs)
        return self._lowerings[key]

    def blocks(self, sizes: Mapping[str, int]) -> Iterator[Block]:
        """The calls, not executed, of a run in blocks of `sizes`, in the order they run."""
        split = tuple(dim for dim in self.call.blocking if sizes[dim] < self.sizes[dim])
        lowered = self.lowered(sizes)

        def walk(dims: tuple[str, ...], chosen: dict[str, range]) -> Iterator[Block]:
            if not dims:
                elements = self._elements(chosen)
                yield Block(elements, lowered, self._operands(chosen, sizes), None)
                return
            total, size = self.sizes[dims[0]], sizes[dims[0]]
            for start in range(0, total, size):
                yield from walk(dims[1:], {**chosen, dims[0]: range(start, min(start + size, total))})

        yield from walk(split, {})

    def run(
        self, limit: int, *, observe: Callable[[Block], None] | None = None,
        stopped: Callable[[], bool] | None = None,
    ) -> Ran | DoesNotFit | Stopped:
        """Run in the largest blocks found to fit `limit` bytes, or return that none fits before anything executes."""
        import jax
        import numpy as np

        chosen = self._choose(limit)
        if isinstance(chosen, DoesNotFit):
            return chosen
        sizes, program = chosen
        stopped = stopped or (lambda: False)
        reductions = {name: self._reduction(name) for name in self.call.reductions}
        before = memory.peak_bytes()
        _enter(progress.RUNNING)
        split = tuple(dim for dim in self.call.blocking if sizes[dim] < self.sizes[dim])
        if not split:
            if stopped():
                return Stopped()
            with self._stepping(1):
                raw = jax.block_until_ready(program.compiled(*self._arrays))
            if observe is not None:
                observe(Block(self._elements({}), program.lowered, self._arrays, raw))
            self._consume({}, raw)
            outputs = {name: jax.tree.map(np.asarray, raw[name]) for name in self.kept}
            del raw
        else:
            outputs = {
                name: jax.tree.map(lambda spec: np.empty(spec.shape, spec.dtype), self._product[name])
                for name in self.kept
            }
            if not self._walk(split, sizes, program, outputs, {}, 1, observe, stopped):
                return Stopped()
        reductions = {
            name: jax.tree.map(np.asarray, reductions[name].compiled(outputs[reduction.output]))
            for name, reduction in self.call.reductions.items()
        }
        return Ran(
            outputs=outputs, reductions=reductions, block=sizes,
            predicted=program.bytes + (self._held if split else 0), measured=memory.peak_bytes() - before,
        )

    def run_admitted(
        self, *, observe: Callable[[Block], None] | None = None, stopped: Callable[[], bool] | None = None,
    ) -> Ran | Refused | Stopped:
        """Claim the call's memory from the Host and run in the blocks its grant allows."""
        return Admission().run(self, observe=observe, stopped=stopped)

    def _element(self, *leaves):
        return dict(self.call.fn(self._structure.unflatten(leaves)))

    @property
    def _held(self) -> int:
        return self.product_bytes if self.cpu else 0

    @property
    def _smallest(self) -> dict[str, int]:
        """The smallest block of each blockable dimension, `SMALLEST_BLOCK` elements or all of a smaller one."""
        return {dim: min(self.sizes[dim], SMALLEST_BLOCK) for dim in self.call.blocking}

    def _scale(self, sizes: Mapping[str, int]) -> int:
        return math.prod(sizes[dim] for dim in self.call.blocking)

    def _exact(self, sizes: Mapping[str, int]) -> int:
        """The bytes of a call's arguments and outputs, known from their shapes."""
        import jax

        arguments = sum(
            array.dtype.itemsize * math.prod(sizes[dim] for dim in dims) * math.prod(array.shape[len(dims):])
            for array, dims in zip(self._arrays, self._dims)
        )
        outputs = sum(
            spec.dtype.itemsize * spec.size * math.prod(sizes[dim] for dim in self.carries[name])
            for name, tree in self._element_shapes.items() for spec in jax.tree.leaves(tree)
        )
        return arguments + outputs

    def _estimate(self, sizes: Mapping[str, int], base: Mapping[str, int], base_bytes: int) -> int:
        """A call's bytes in blocks of `sizes`: its arguments and outputs exactly, and the temporaries of the call
        compiled in blocks of `base`, scaled by the ratio of elements."""
        temporaries = max(base_bytes - self._exact(base), 0) * self._scale(sizes) / self._scale(base)
        return (self._held if sizes != self.sizes else 0) + self._exact(sizes) + math.ceil(temporaries)

    def _choose(self, limit: int) -> tuple[dict[str, int], _Program] | DoesNotFit:
        if self.need <= limit:
            return dict(self.sizes), self._whole
        sizes, base, base_bytes = dict(self.sizes), dict(self.sizes), self._whole.bytes
        while True:
            while (dim := next(
                    (dim for dim in self.call.blocking if sizes[dim] > self._smallest[dim]), None)) is not None:
                sizes[dim] = max(-(-sizes[dim] // 2), self._smallest[dim])
                if self._estimate(sizes, base, base_bytes) <= limit:
                    break
            if sizes == base:
                return DoesNotFit(needed=self._held + base_bytes if sizes != self.sizes else self.need, limit=limit)
            _enter(COMPILING)
            program = self._program(sizes)
            if self._held + program.bytes <= limit:
                return dict(sizes), program
            base, base_bytes = dict(sizes), program.bytes

    def _program(self, sizes: Mapping[str, int]) -> _Program:
        key = tuple(sizes[dim] for dim in self.call.dimensions)
        if key not in self._programs:
            lowered = self.lowered(sizes)
            _enter(COMPILING)
            self._programs[key] = self._compile(lowered)
        return self._programs[key]

    def _reduction(self, name: str) -> _Program:
        if name not in self._compiled_reductions:
            _enter(COMPILING)
            self._compiled_reductions[name] = self._compile(self.reductions[name])
        return self._compiled_reductions[name]

    def _compile(self, lowered: jax.stages.Lowered) -> _Program:
        compiled = self._compiler(lowered)
        return _Program(lowered, compiled, memory.compiled_bytes(compiled))

    def _elements(self, chosen: Mapping[str, range]) -> dict[str, range]:
        return {dim: chosen.get(dim, range(size)) for dim, size in self.sizes.items()}

    def _operands(self, chosen: Mapping[str, range], sizes: Mapping[str, int]) -> tuple[Any, ...]:
        return tuple(_select(array, dims, chosen, sizes) for array, dims in zip(self._arrays, self._dims))

    def _stepping(self, span: int):
        return progress.stepping(self.call.steps, span=span) if self.call.steps else nullcontext()

    def _walk(
        self, split: tuple[str, ...], sizes: Mapping[str, int], program: _Program, outputs: dict[str, Any],
        chosen: dict[str, range], span: int, observe: Callable[[Block], None] | None, stopped: Callable[[], bool],
    ) -> bool:
        if not split:
            if stopped():
                return False
            with self._stepping(span):
                self._block(sizes, program, outputs, chosen, observe)
            return True
        dim, rest = split[0], split[1:]
        total, size = self.sizes[dim], sizes[dim]
        with progress.counting(total, span=span) as count:
            for start in range(0, total, size):
                elements = range(start, min(start + size, total))
                if not self._walk(rest, sizes, program, outputs, {**chosen, dim: elements}, len(elements), observe,
                                  stopped):
                    return False
                count.advance(len(elements))
        return True

    def _block(
        self, sizes: Mapping[str, int], program: _Program, outputs: dict[str, Any], chosen: Mapping[str, range],
        observe: Callable[[Block], None] | None,
    ) -> None:
        import jax
        import numpy as np

        operands = self._operands(chosen, sizes)
        raw = jax.block_until_ready(program.compiled(*operands))
        if observe is not None:
            observe(Block(self._elements(chosen), program.lowered, operands, raw))
        self._consume(chosen, raw)
        for name in self.kept:
            carried = self.carries[name]
            if not self._first(chosen, carried):
                continue
            into = tuple(slice(chosen[dim].start, chosen[dim].stop) if dim in chosen else slice(None) for dim in carried)
            take = _take(chosen, carried)

            def write(product, block, into=into, take=take):
                product[into] = np.asarray(block)[take]

            jax.tree.map(write, outputs[name], raw[name])

    @staticmethod
    def _first(chosen: Mapping[str, range], carried: tuple[str, ...]) -> bool:
        """Whether this block is the first along every split dimension an output does not carry."""
        return all(elements.start == 0 for dim, elements in chosen.items() if dim not in carried)

    def _consume(self, chosen: Mapping[str, range], raw: Mapping[str, Any]) -> None:
        import jax
        import numpy as np

        stream = self.call.stream
        if stream is None:
            return
        names = [name for name in sorted(stream.outputs) if self._first(chosen, self.carries[name])]
        if names:
            stream.consume(self._elements(chosen), {
                name: jax.tree.map(lambda block, take=_take(chosen, self.carries[name]): np.asarray(block)[take], raw[name])
                for name in names
            })


class Admission:
    """The memory one job holds for all its calls, claimed from the Host by the first call that runs and kept for the
    rest, so that a job's later calls do not wait behind other jobs' claims.

    A call that does not fit what is held claims again; when a fresh grant covers the estimated least and still no
    blocks fit, the exact least is claimed.
    """

    def __init__(self) -> None:
        self.bytes: int | None = None

    def hold(self, need: int, least: int) -> int | Refused | Stopped:
        """Claim the memory of a whole job before its calls run: ``need`` bytes, or at least ``least``. The bytes
        granted are held for the job's calls, which run within them."""
        granted = memory.claim(need, least)
        if not isinstance(granted, memory.Grant):
            return granted
        self.bytes = granted.bytes
        return granted.bytes

    def run(
        self, prepared: Prepared, *, observe: Callable[[Block], None] | None = None,
        stopped: Callable[[], bool] | None = None,
    ) -> Ran | Refused | Stopped:
        least = prepared.least
        while True:
            claimed = self.bytes is None
            if claimed:
                granted = memory.claim(max(prepared.need, least), least, stopped=stopped)
                if not isinstance(granted, memory.Grant):
                    return granted
                self.bytes = granted.bytes
            result = prepared.run(self.bytes, observe=observe, stopped=stopped)
            if not isinstance(result, DoesNotFit):
                return result
            if claimed:
                if result.needed <= least:
                    raise AssertionError(f"A call granted {self.bytes} bytes for its least {least} did not fit")
                least = result.needed
            self.bytes = None


def _is_along(leaf: Any) -> bool:
    return isinstance(leaf, Along)


def _array(leaf: Any) -> Any:
    return leaf.array if isinstance(leaf, Along) else leaf


def _dims(leaf: Any) -> tuple[str, ...]:
    return leaf.dims if isinstance(leaf, Along) else ()


def _sizes(call: MappedCall, arrays: Sequence[Any], dims: Sequence[tuple[str, ...]]) -> dict[str, int]:
    order = {dim: index for index, dim in enumerate(call.dimensions)}
    if len(order) != len(call.dimensions) or not set(call.blocking) <= set(order) \
            or len(set(call.blocking)) != len(call.blocking):
        raise ValueError("A mapped call's dimensions and blocking must name distinct dimensions")
    sizes: dict[str, int] = {}
    for array, carried in zip(arrays, dims):
        if [order.get(dim, -1) for dim in carried] != sorted(order.get(dim, -1) for dim in carried) \
                or not set(carried) <= set(order) or len(set(carried)) != len(carried):
            raise ValueError(f"An input carries {carried}, not distinct dimensions in the order {call.dimensions}")
        for dim, size in zip(carried, array.shape):
            if sizes.setdefault(dim, size) != size:
                raise ValueError(f"Inputs disagree on the size of dimension {dim!r}")
    if missing := [dim for dim in call.dimensions if dim not in sizes]:
        raise ValueError(f"No input carries dimension {missing}")
    return {dim: sizes[dim] for dim in call.dimensions}


def _check(
    call: MappedCall, outputs: Sequence[str], carries: Mapping[str, tuple[str, ...]], streamed: frozenset[str],
) -> None:
    if unknown := (set(call.carries) | streamed) - set(outputs):
        raise ValueError(f"No output is named {sorted(unknown)}")
    for name, reduction in call.reductions.items():
        if reduction.output not in carries or reduction.over not in carries[reduction.output]:
            raise ValueError(f"Reduction {name!r} is over a dimension its output does not carry")
        if reduction.output in streamed:
            raise ValueError(f"Reduction {name!r} is over a streamed output")


def _take(chosen: Mapping[str, range], carried: tuple[str, ...]) -> tuple[slice, ...]:
    """The real elements of a block's output, without its padding."""
    return tuple(slice(0, len(chosen[dim])) if dim in chosen else slice(None) for dim in carried)


def _reduction(reduction: Reduction, carried: tuple[str, ...]) -> Callable[[Any], Any]:
    import jax

    remaining, axes = list(carried), []
    for dim in carried:
        if dim != reduction.over:
            axes.append(remaining.index(dim))
            remaining.remove(dim)
    fn = reduction.fn
    for axis in reversed(axes):
        fn = jax.vmap(fn, in_axes=axis)
    return fn


def _select(array: Any, dims: tuple[str, ...], chosen: Mapping[str, range], sizes: Mapping[str, int]) -> Any:
    import numpy as np

    for axis, dim in enumerate(dims):
        if dim not in chosen:
            continue
        elements, size = chosen[dim], sizes[dim]
        index = slice(elements.start, elements.stop) if len(elements) == size \
            else np.minimum(np.arange(elements.start, elements.start + size), elements.stop - 1)
        array = array[(slice(None),) * axis + (index,)]
    return array


def _enter(name: str) -> None:
    """Enter the phase `name` unless the job is in it or already running: a compile within a running job, such as
    the next checkpoint's, counts as its work."""
    reporter = progress.current()
    if reporter.phase_name not in (progress.RUNNING, name):
        reporter.phase(name)


__all__ = [
    "Admission", "Along", "Block", "DoesNotFit", "MappedCall", "Prepared", "Ran", "Reduction", "Refused", "Stopped",
    "Stream", "prepare", "run", "run_admitted", "stack", "stack_calls",
]
