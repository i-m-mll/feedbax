"""Create a synthetic two-replica archive that fits the authored Model on Load."""

from collections.abc import Callable, Mapping
from pathlib import Path

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.compiler.model_document import complete_model_fields
from feedbax.contracts.method_checkpoint import MethodCheckpointModel
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.task_document import TaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.model_archive import export_model_archive
from feedbax.host.model_checkpoint import SemanticModelWriter
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.model_tree import MODEL_CHECKPOINT_STORE
from feedbax.runtime.graph import Graph


def publish_model_archive(
    model: ModelDocument,
    task: TaskDocument,
    registry: ApplicationRegistryBundle,
    transaction: Path,
    *,
    input_bindings: Mapping[str, str],
    second_replica: Callable[[Graph], Graph],
    replica_ids: tuple[str, str] = ("a", "b"),
) -> tuple[Graph, Graph, bytes, MethodCheckpointModel]:
    selected = complete_model_fields(model.with_keyed_root_ports(), registry.components)
    trial = compile_trial_execution(
        selected, task, registry.components, registry.expression_functions, python_tasks=registry.python_tasks,
        input_bindings=dict(input_bindings),
    )
    assert isinstance(trial, PreparedTrialExecution), trial
    template = trial.executable.graph
    other = second_replica(template)
    writer = SemanticModelWriter.for_graph(trial.executable.resolved.graph, None, registry.components)
    assert writer is not None
    checkpoint = writer.publish(transaction, (template, other), templates=(template, template), replica_ids=replica_ids)
    store = ImmutableArtifactBlobProvider(transaction / MODEL_CHECKPOINT_STORE)
    archive = export_model_archive(store, checkpoint.tree, checkpoint.encoding)
    assert isinstance(archive, bytes), archive
    return template, other, archive, checkpoint
