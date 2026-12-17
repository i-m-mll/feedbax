"""Run an operation on the exact inputs bound by the managed Store."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from feedbax.contracts.jobs import MemoryExceedsBudget
from feedbax.contracts.model_input import read_document_input
from feedbax.contracts.operation import ModelPort, TaskPort
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.retained_state import STATE_FIELD, state_field_components
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument
from feedbax.dataset import Dataset, Variable
from feedbax.analysis.operations import DatasetCall, Wanted
from feedbax.host import progress
from feedbax.host.delivery import current_delivery
from feedbax.host.io import append
from feedbax.host.memory import Refused, Stopped
from feedbax.mapped_call import Admission, Ran, prepare, stack_calls
from feedbax.analysis.operation_inputs import (
    OperationParametersInvalid,
    candidate_variables,
    dataset_port,
    require_task_source,
    sample_operation_task,
    verify_dataset,
)
from feedbax.analysis.selector_settings import selected_coordinates
from feedbax.dataset_replicates import replicate_ids, select_replicate, stack_replicates
from feedbax.tasks.document import PendingTrial
from feedbax.tasks.registry import resolve_python_task_instance
from feedbax.trial_dataset_coordinates import trial_variable_coordinates

if TYPE_CHECKING:
    from pydantic import BaseModel

    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.contracts.operation import DatasetPort
    from feedbax.mapped_call import MappedCall
    from feedbax.contracts.effective_success import Bindings
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.plugins.declarations import ResolvedDeclaration


def _sampling_seed(port: TaskPort, parameters: BaseModel, datasets: Mapping[str, Dataset]) -> int | None:
    if port.seed_input is not None:
        attrs = datasets[port.seed_input].descriptor.attrs
        seed = attrs.get("seed")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError(f"Input {port.seed_input!r} has no valid Task sampling seed")
        return seed
    return getattr(parameters, port.seed_parameter) if port.seed_parameter is not None else None


def _check_members(role: str, source: Dataset, ids: tuple[str, ...]) -> None:
    descriptor = source.descriptor
    dim = descriptor.attrs.get("task_member_dimension")
    if (
        not isinstance(dim, str) or dim not in descriptor.coords
        or descriptor.coords[dim].dims != (dim,) or tuple(source.data(dim).tolist()) != ids
    ):
        raise ValueError(f"The members of input {role!r} differ from the sampled Task")


class OperationStopped(Exception):
    """The job was asked to stop while an operation's call waited for memory."""


class OperationRefused(Exception):
    """An operation's call needs more memory than runs may use."""

    def __init__(self, refused: Refused) -> None:
        self.refusal = MemoryExceedsBudget(needed=refused.needed, budget=refused.budget)
        super().__init__(self.refusal.text())


REPLICATE = "replicate"


def input_port(operation: RegisteredOperation, role: str, parameters: BaseModel, dataset: Dataset) -> DatasetPort:
    """The port of ``dataset`` as the input ``role`` of ``operation`` reads it under ``parameters``: each field the
    operation reads states its type, and each coordinate a setting names lists its values, from which
    a resolver states the sizes its output takes from them."""
    port = operation.port(role, parameters)
    selected = candidate_variables(port, parameters, dataset.descriptor.variables, [
        setting for setting in port.selected_variables
        if port.schema_ids == "any" or setting in operation.variable_refusals
    ])
    choices = parameters.model_dump(mode="json", by_alias=True) if operation.setting_paths else {}
    named = tuple(selected_coordinates(port, choices, operation.setting_paths)) if choices else ()
    coordinates = named
    if any(output.fields == "resolved" and output.carries == role for output in operation.definition.outputs.values()):
        coordinates = tuple(dataset.descriptor.coords)
    reader = operation.reader(role, parameters)
    read = (*dataset.descriptor.variables, *dataset.descriptor.coords) if reader is None else tuple(reader.settings_read)
    opened = dataset_port(dataset, selected=(*selected, *read), selected_coordinates=(*coordinates, *read))
    listed = {
        name: field.model_copy(update={"inline_values": tuple(values.ravel().tolist())})
        for name in named if (field := opened.coordinates.get(name)) is not None
        and field.inline_values is None
        and (values := np.asarray(dataset.data(name))).dtype.kind in "biuf"
        and (values.dtype.kind != "f" or np.isfinite(values).all())
    }
    return opened.model_copy(update={"coordinates": opened.coordinates | listed}) if listed else opened


def run_operation(
    operation: ResolvedDeclaration[RegisteredOperation],
    parameters: BaseModel,
    bindings: Bindings,
    datasets: Mapping[str, Dataset],
    *,
    registry: ApplicationRegistryBundle,
    artifacts: ImmutableArtifactBlobProvider,
    admission: Admission | None = None,
    wanted: Wanted = None,
) -> dict[str, Dataset]:
    """Run an operation on every replicate of its inputs, and return each of its outputs by name. An operation that
    takes the variables `wanted` of its outputs makes only those.

    An operation that returns its Datasets runs once per replicate, counted. One that returns a `DatasetCall` runs as
    one mapped call over every replicate, in the blocks `admission`'s memory allows, which reports its own progress.
    """
    definition = operation.value.definition
    takes = operation.value.takes_wanted and wanted is not None
    if numerical := definition.numerical:
        import jax

        bits = 64 if jax.config.jax_enable_x64 else 32
        backend = jax.default_backend()
        if (backend, bits) != (numerical.backend, numerical.floating_point_bits):
            raise ValueError(
                f"Operation {definition.key!r} requires {numerical.backend} float{numerical.floating_point_bits}, "
                f"worker has {backend} float{bits}"
            )

    arguments: dict = dict(datasets)
    task_source = None
    model_role = None
    model_member = None
    for role, port in definition.inputs.items():
        if isinstance(port, TaskPort):
            (member,) = bindings[role]
            installed = registry.python_tasks.get(port.task_key) if port.task_key is not None else None
            task_source = require_task_source(
                role, read_document_input(member.content, artifacts), installed.key if installed else port.task_key,
            )
            if isinstance(task_source, PythonTaskSelection):
                task = resolve_python_task_instance(task_source, registry.python_tasks)
                if isinstance(task, tuple):
                    raise ValueError(task[0].reason)
                if task.definition.parameters is not operation.value.task_parameters:
                    raise ValueError(f"Operation {definition.key!r} declares the wrong settings for {port.task_key!r}")
                arguments[role] = task
            else:
                arguments[role] = task_source
        elif isinstance(port, ModelPort):
            model_role = role
            (model_member,) = bindings[role]

    model = None
    pair = None
    prepared = operation.value.prepared_task
    if model_member is not None:
        from feedbax.execution.trial_resolution import PreparedTrialExecution, resolve_trial_objective
        from feedbax.objectives.document import ObjectiveUse
        from feedbax.host.model_input import bound_model_source, prepare_model_task, reconstruct_model

        source, producer_documents = bound_model_source(model_member, artifacts)
        paired_task = task_source or (producer_documents.task_source if producer_documents is not None else None)
        if paired_task is None:
            model = reconstruct_model(source, registry=registry, artifacts=artifacts)
        else:
            input_bindings = producer_documents.bindings_for_same_task(paired_task) if producer_documents is not None else None
            objective = None
            objective_use = ObjectiveUse.INHERITED
            if definition.requires_objective(parameters):
                bound = None
                if members := bindings.get("objective"):
                    (member,) = members
                    bound = read_document_input(member.content, artifacts)
                    assert isinstance(bound, ObjectiveDocument)
                objective, objective_use = resolve_trial_objective(
                    bound, producer_documents.objective if producer_documents is not None else None,
                )
                if objective is None:
                    raise ValueError("This operation requires an Objective.")
            paired = prepare_model_task(
                source, paired_task, registry=registry, artifacts=artifacts, input_bindings=input_bindings,
                objective=objective, objective_use=objective_use, input_driver=operation.value.input_driver(parameters),
            )
            if isinstance(paired, tuple):
                raise ValueError(paired[0].reason)
            model, pair = paired.model, paired.paired
            if prepared is not None:
                arguments[prepared[0]] = pair if prepared[1] is PreparedTrialExecution else pair.execution
        if isinstance(model, tuple):
            raise ValueError(model[0].reason)

    ids = model.replica_ids if model is not None else None
    mapped = {}
    for role, dataset in datasets.items():
        port = operation.value.port(role, parameters)
        if port.uses_replicate_axis or (coordinates := replicate_ids(dataset)) is None:
            verify_dataset(dataset, port, parameters)
            continue
        if ids is None:
            ids = coordinates
        elif set(ids) != set(coordinates):
            raise ValueError(f"Dataset input {role!r} has different replicate IDs from the operation inputs")
        mapped[role] = {key: position for position, key in enumerate(coordinates)}

    def begin(inputs) -> tuple[Dataset | Mapping[str, Dataset] | DatasetCall, Callable[[Dataset | Mapping[str, Dataset]], dict[str, Dataset]]]:
        ports = {
            name: input_port(operation.value, name, parameters, value)
            for name, value in inputs.items() if isinstance(value, Dataset)
        }
        fitted = operation.value.resolve_outputs(ports, parameters)
        if isinstance(fitted, tuple):
            raise OperationParametersInvalid(fitted)
        if takes and wanted is not None:
            fitted = {role: port if (names := wanted.get(role)) is None else port.model_copy(update={
                "variables": {name: field for name, field in port.variables.items() if name in names},
            }) for role, port in fitted.items()}
        sampled = seed = None
        if prepared is not None:
            role = prepared[0]
            task_port = definition.inputs[role]
            assert isinstance(task_port, TaskPort)
            seed = _sampling_seed(task_port, parameters, inputs)
            execution = inputs[role]
            sampled = sample_operation_task(execution, seed=seed)
            if task_port.seed_input is not None:
                _check_members(task_port.seed_input, inputs[task_port.seed_input], sampled.ids)
            inputs = inputs | {role: sampled}
        if any(output.model_state_dimension is not None for output in definition.outputs.values()):
            assert pair is not None
            if pair.retained_state.opaque_owners:
                raise ValueError("The Model has a state without a declared layout.")
        returned: Any = operation.defining_object(
            params=parameters, **operation.value.arguments(inputs, parameters), **({"wanted": wanted} if takes else {}),
        )
        if operation.value.returns_call:
            expected = isinstance(returned, DatasetCall)
        elif len(definition.outputs) == 1:
            expected = isinstance(returned, Dataset)
        else:
            expected = isinstance(returned, Mapping) and returned.keys() == definition.outputs.keys() and all(
                isinstance(value, Dataset) for value in returned.values()
            )
        if not expected:
            raise TypeError(f"Operation {definition.key!r} returned a value other than its declared outputs")
        return returned, lambda result: {
            role: finish(role, value, inputs, sampled, fitted[role], seed)
            for role, value in (result.items() if isinstance(result, Mapping) else ((next(iter(definition.outputs)), result),))
        }

    def finish(output_role: str, result: Dataset, inputs, sampled, fitted, seed) -> Dataset:
        output = definition.outputs[output_role]
        if output.member_dimension is not None:
            assert sampled is not None and pair is not None

            dimension = output.member_dimension
            task = pair.execution.task
            values = sampled.trials.prepared.values if isinstance(sampled.trials, PendingTrial) else sampled.trials.variables
            document = pair.task_source if isinstance(pair.task_source, TaskDocument) else None
            coordinates = trial_variable_coordinates(task.interface, values, dimension=dimension, task=document)
            coordinates[dimension] = Variable(np.asarray(sampled.ids), (dimension,))
            result = result.inherit_coordinates(
                Dataset.from_arrays({}, coords=coordinates),
                attrs={"seed": seed if seed is not None else 0, "task_member_dimension": dimension},
            )
            _check_members(output_role, result, sampled.ids)
        elif output.carries is not None and output_role not in operation.value.resolvers:
            result = result.inherit_coordinates(inputs[output.carries])
        if output.model_state_dimension is not None:
            assert pair is not None
            expected = state_field_components(pair.retained_state.fields)
            if tuple(result.data(STATE_FIELD).tolist()) != expected:
                raise ValueError("The delivered state coordinate differs from the resolved Model layout.")
        verify_dataset(result, fitted, check_dtypes=True)
        if output_role in operation.value.resolvers:
            actual = dataset_port(result)
            for provided, expected in ((actual.variables, fitted.variables), (actual.coordinates, fitted.coordinates)):
                if output.fields != "declared" and provided.keys() != expected.keys():
                    raise ValueError(f"Operation output fields differ from its resolved port: {sorted(provided.keys() ^ expected.keys())}")
                for name, field in expected.items():
                    properties = {"inline_values", "dtype"}
                    if provided[name].model_dump(exclude=properties) != field.model_dump(exclude=properties):
                        raise ValueError(f"Operation output field {name!r} does not match its resolved port")
                    if output.fields == "input" and field.inline_values is not None and (
                        provided[name].inline_values or tuple(np.asarray(result.data(name)).ravel().tolist())
                    ) != field.inline_values:
                        raise ValueError(f"Operation output field {name!r} does not match its resolved values")
        return result

    def replicate(position: int, key: str) -> dict:
        inputs = dict(arguments)
        for role, positions in mapped.items():
            dataset = select_replicate(datasets[role], positions[key])
            port = operation.value.port(role, parameters)
            verify_dataset(dataset, port, parameters)
            inputs[role] = dataset
        if model is not None:
            graph = model.graphs[position]
            inputs[model_role] = graph
            if pair is not None and prepared is not None and prepared[1] is PreparedTrialExecution:
                inputs[prepared[0]] = replace(pair, executable=replace(pair.executable, graph=graph))
        return inputs

    if operation.value.returns_call:
        begun = [begin(arguments)] if ids is None else [begin(replicate(*item)) for item in enumerate(ids)]
        calls = [call for call, _ in begun]
        assert all(isinstance(call, DatasetCall) for call in calls)
        results = _run_calls(calls, admission or Admission())  # type: ignore[arg-type]
        finished = [complete(result) for (_, complete), result in zip(begun, results, strict=True)]
    elif ids is None:
        returned, complete = begin(arguments)
        assert not isinstance(returned, DatasetCall)
        return complete(returned)
    else:
        finished = []
        for position, key in progress.track(tuple(enumerate(ids))):
            returned, complete = begin(replicate(position, key))
            assert not isinstance(returned, DatasetCall)
            finished.append(complete(returned))
    if ids is None:
        return finished[0]
    return {role: _with_counts(
        stack_replicates(ids, [each[role] for each in finished]), datasets.get(definition.outputs[role].carries or ""),
    ) for role in definition.outputs}


def _with_counts(result: Dataset, source: Dataset | None) -> Dataset:
    """``result``, made one replicate at a time, with the coordinates of ``source`` that count the replicates, which
    no replicate holds."""
    if source is None:
        return result
    counts = [name for name, field in source.descriptor.coords.items() if field.counts == REPLICATE]
    return result.inherit_coordinates(source, names=counts) if counts else result


def _run_calls(calls: list[DatasetCall], admission: Admission) -> list[Dataset]:
    """Run the replicates' calls as one call over the replicates, and finish each replicate's Dataset."""
    call: MappedCall = calls[0].call if len(calls) == 1 else stack_calls([each.call for each in calls], REPLICATE)
    ran = admission.run(prepare(call))
    if isinstance(ran, Refused):
        raise OperationRefused(ran)
    if isinstance(ran, Stopped):
        raise OperationStopped()
    assert isinstance(ran, Ran)
    try:
        log = current_delivery().event_log
    except KeyError:
        pass
    else:
        append(log, "memory_use", {"predicted": ran.predicted, "measured": ran.measured})
    if len(calls) == 1:
        return [calls[0].finish(ran.outputs, ran.reductions)]
    return [
        each.finish(
            {name: _element(value, index) for name, value in ran.outputs.items()},
            {name: _element(value, index) for name, value in ran.reductions.items()},
        )
        for index, each in enumerate(calls)
    ]


def _element(tree, index: int):
    import jax

    return jax.tree.map(lambda value: value[index], tree)
