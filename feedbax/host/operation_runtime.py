"""Run an operation on the exact inputs bound by the managed Store."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE, ImportedModelSource, decode_imported_model_document

from feedbax.contracts.model_input import (
    INITIAL_MODEL_MEDIA_TYPE,
    InitialModelSource,
    read_document_input,
)
from feedbax.contracts.operation import DatasetInputPort, ModelPort, TaskPort
from feedbax.contracts.objective_document import ObjectiveDocument
from feedbax.contracts.retained_state import STATE_FIELD, state_field_components
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument
from feedbax.dataset import Dataset, Variable
from feedbax.analysis.operations import DatasetCall
from feedbax.host import progress
from feedbax.host.delivery import current_delivery
from feedbax.host.io import append
from feedbax.host.memory import Refused, Stopped
from feedbax.mapped_call import Admission, Ran, prepare, stack_calls
from feedbax.analysis.operation_inputs import (
    OperationParametersInvalid,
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
        super().__init__(refused.error()["message"])
        self.refused = refused


REPLICATE = "replicate"


def run_operation(
    operation: ResolvedDeclaration[RegisteredOperation],
    parameters: BaseModel,
    bindings: Bindings,
    datasets: Mapping[str, Dataset],
    *,
    registry: ApplicationRegistryBundle,
    artifacts: ImmutableArtifactBlobProvider,
    admission: Admission | None = None,
) -> Dataset:
    """Run an operation on every replicate of its inputs.

    An operation that returns a Dataset runs once per replicate, counted. One that returns a `DatasetCall` runs as
    one mapped call over every replicate, in the blocks `admission`'s memory allows, which reports its own progress.
    """
    definition = operation.value.definition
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
            installed = registry.python_tasks.resolve(port.task_key) if port.task_key is not None else None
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
        from feedbax.persistence.model_input import model_product_source
        from feedbax.host.model_input import ImportedModelWeights, prepare_model_task, reconstruct_model

        producer_documents = None
        if model_member.content.media_type == INITIAL_MODEL_MEDIA_TYPE:
            source = read_document_input(model_member.content, artifacts)
            if not isinstance(source, InitialModelSource):
                raise ValueError(f"Operation input {model_role!r} requires an initial Model document")
        elif model_member.content.media_type == IMPORTED_MODEL_MEDIA_TYPE:
            imported = read_document_input(model_member.content, artifacts)
            assert isinstance(imported, ImportedModelSource)
            pinned = decode_imported_model_document(artifacts.get_object(imported.model))
            source = ImportedModelWeights(
                tree=imported.weights, encoding=imported.encoding, initial=InitialModelSource(document=pinned),
            )
        else:
            source, producer_documents = model_product_source(model_member, artifacts=artifacts)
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
        port = definition.inputs[role]
        assert isinstance(port, DatasetInputPort)
        if port.uses_replicate_axis or (coordinates := replicate_ids(dataset)) is None:
            verify_dataset(dataset, port, parameters)
            continue
        if ids is None:
            ids = coordinates
        elif set(ids) != set(coordinates):
            raise ValueError(f"Dataset input {role!r} has different replicate IDs from the operation inputs")
        mapped[role] = {key: position for position, key in enumerate(coordinates)}

    ((output_role, output),) = definition.outputs.items()
    choices = parameters.model_dump(mode="json", by_alias=True) if operation.value.setting_paths else {}

    def begin(inputs) -> tuple[Dataset | DatasetCall, Callable[[Dataset], Dataset]]:
        ports = {}
        for name, value in inputs.items():
            if isinstance(value, Dataset):
                port = definition.inputs[name]
                assert isinstance(port, DatasetInputPort)
                selected = (getattr(parameters, setting) for setting in port.selected_variables
                            if port.schema_ids == "any" or setting in operation.value.variable_refusals)
                coordinates = selected_coordinates(port, choices, operation.value.setting_paths) if choices else ()
                ports[name] = dataset_port(value, selected=selected, selected_coordinates=coordinates)
        fitted = operation.value.resolve_output(ports, parameters)
        if isinstance(fitted, tuple):
            raise OperationParametersInvalid(fitted)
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
        if output.model_state_dimension is not None:
            assert pair is not None
            if pair.retained_state.opaque_owners:
                raise ValueError("The Model has a state without a declared layout.")
        returned = operation.defining_object(params=parameters, **inputs)
        expected = DatasetCall if operation.value.returns_call else Dataset
        if not isinstance(returned, expected):
            raise TypeError(f"Operation {definition.key!r} returned a value that is not a {expected.__name__}")
        return returned, lambda result: finish(result, inputs, sampled, fitted, seed)

    def finish(result: Dataset, inputs, sampled, fitted, seed) -> Dataset:
        if output.member_dimension is not None:
            assert sampled is not None and pair is not None
            import numpy as np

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
        elif output.carries is not None and operation.value.output_resolver is None:
            result = result.inherit_coordinates(inputs[output.carries])
        if output.model_state_dimension is not None:
            assert pair is not None
            expected = state_field_components(pair.retained_state.fields)
            if tuple(result.data(STATE_FIELD).tolist()) != expected:
                raise ValueError("The delivered state coordinate differs from the resolved Model layout.")
        verify_dataset(result, fitted, check_dtypes=True)
        if operation.value.output_resolver is not None:
            actual = dataset_port(result)
            for provided, expected in ((actual.variables, fitted.variables), (actual.coordinates, fitted.coordinates)):
                if output.schema_ids == "input" and provided.keys() != expected.keys():
                    raise ValueError("The operation's restricted output must preserve its input fields.")
                for name, field in expected.items():
                    properties = {"inline_values", "dtype"}
                    if provided[name].model_dump(exclude=properties) != field.model_dump(exclude=properties):
                        raise ValueError(f"Operation output field {name!r} does not match its resolved port")
                    if output.schema_ids == "input" and field.inline_values is not None and (
                        provided[name].inline_values != field.inline_values
                    ):
                        raise ValueError(f"Operation output field {name!r} does not match its resolved values")
        return result

    def replicate(position: int, key: str) -> dict:
        inputs = dict(arguments)
        for role, positions in mapped.items():
            dataset = select_replicate(datasets[role], positions[key])
            port = definition.inputs[role]
            assert isinstance(port, DatasetInputPort)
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
        return finished[0] if ids is None else stack_replicates(ids, finished)
    if ids is None:
        returned, complete = begin(arguments)
        assert isinstance(returned, Dataset)
        return complete(returned)
    results = []
    for position, key in progress.track(tuple(enumerate(ids))):
        returned, complete = begin(replicate(position, key))
        assert isinstance(returned, Dataset)
        results.append(complete(returned))
    return stack_replicates(ids, results)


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
