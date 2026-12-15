"""Resolve exact model inputs against the running application's declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from feedbax.compiler.graph import ExecutableGraph, GraphCompilationError, GraphDocument, GraphResolution, realize_graph, resolve_graph
from feedbax.compiler.model_document import (
    ModelCompilationProblem, graph_at_model_precision, lower_model_document, model_input_relay,
)
from feedbax.execution.trial_resolution import PreparedTrialExecution, declared_model_input_prototypes, resolve_trial_execution
from feedbax.contracts.expression_values import Problem, ProblemCode
from feedbax.contracts.model_input import CheckpointModelSource, InitialModelSource, ModelSource, SynthesizedModelSource
from feedbax.contracts.model_occurrence import graph_leaf_specs
from feedbax.contracts.model_values import scalar_source_parameters
from feedbax.contracts.project import json_pointer_parts
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.trial_bindings import InputDriver
from feedbax.objectives.document import ObjectiveUse
from feedbax.runtime._graph_key_schedule import model_initialization_key
from feedbax.host.model_archive import read_fitted_imported_replicas
from feedbax.host.model_checkpoint import ModelCheckpointError, ModelRestoreTarget, ModelSlotPrecision, SemanticModelSlot

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import BoundMember
    from feedbax.contracts.training import TrialDocuments
    from feedbax.compiler.evaluated_model import EvaluatedGraph
    from feedbax.compiler.graph import ResolvedGraph
    from feedbax.component_registry import ComponentRegistry
    from feedbax.contracts.graph import GraphSpec
    from feedbax.contracts.objective_document import ObjectiveDocument
    from feedbax.contracts.task_document import TaskSource
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.runtime.graph import Graph


class ImportedModelWeights(CheckpointModelSource):
    """An archive's immutable learned values, paired with the authored Model selected at Load."""


def bound_model_source(
    member: BoundMember, artifacts: ImmutableArtifactBlobProvider,
) -> tuple[ModelSource, TrialDocuments | None]:
    """The Model a bound input holds, decoded by its media type: an authored Model document, a Loaded Model, or a
    Train's or Synthesize's product with its producer's trial documents."""
    from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE, ImportedModelSource, decode_imported_model_document
    from feedbax.contracts.model_input import INITIAL_MODEL_MEDIA_TYPE, read_document_input
    from feedbax.persistence.model_input import model_product_source

    match member.content.media_type:
        case media_type if media_type == INITIAL_MODEL_MEDIA_TYPE:
            source = read_document_input(member.content, artifacts)
            if not isinstance(source, InitialModelSource):
                raise ValueError(f"Model input {member.key!r} requires an initial Model document")
            return source, None
        case media_type if media_type == IMPORTED_MODEL_MEDIA_TYPE:
            imported = read_document_input(member.content, artifacts)
            assert isinstance(imported, ImportedModelSource)
            pinned = decode_imported_model_document(artifacts.get_object(imported.model))
            return ImportedModelWeights(
                tree=imported.weights, encoding=imported.encoding, initial=InitialModelSource(document=pinned),
            ), None
    source, documents = model_product_source(member, artifacts=artifacts)
    assert isinstance(source, CheckpointModelSource | SynthesizedModelSource)
    return source, documents


def _imported_source_overrides(
    archived: GraphSpec, destination: GraphSpec, components: ComponentRegistry,
) -> dict[str, float]:
    retained = dict(graph_leaf_specs(archived))
    overrides = {}
    for path, node in graph_leaf_specs(destination):
        prior = retained.get(path)
        if prior is None or prior.type != node.type or prior.revision not in (None, node.revision):
            continue
        source = scalar_source_parameters(prior, components)
        for name, value in scalar_source_parameters(node, components).items():
            if name in source and source[name] != value:
                overrides[semantic_key("model", "value", path, name)] = value
    return overrides


@dataclass(frozen=True)
class ReconstructedModel:
    executable: ExecutableGraph
    source: ModelSource
    replica_ids: tuple[str, ...]
    graphs: tuple[Graph, ...]

    @property
    def graph(self) -> Graph:
        if len(self.graphs) != 1:
            raise ValueError("Model contains several replicas")
        return self.graphs[0]

    @property
    def resolved(self) -> ResolvedGraph:
        return self.executable.resolved


@dataclass(frozen=True)
class PreparedModelTask:
    model: ReconstructedModel
    paired: PreparedTrialExecution


def reconstruct_model(
    source: ModelSource,
    *,
    registry: ApplicationRegistryBundle,
    artifacts: ImmutableArtifactBlobProvider,
    template: ExecutableGraph | GraphResolution | None = None,
    variant: ExecutableGraph | GraphResolution | None = None,
    variant_seed: int | None = None,
    source_overrides: Mapping[str, float] | None = None,
    slot: SemanticModelSlot | None = None,
    fresh: frozenset[str] = frozenset(),
) -> ReconstructedModel | tuple[Problem, ...]:
    """Build an initial model or restore parameter values onto a compiled template.

    `fresh` names the variant's values that the checkpoint lacks and that keep the variant's own initialisation.
    """
    if variant_seed is not None and not isinstance(variant, GraphResolution):
        return (Problem(
            code=ProblemCode.STRUCTURE, path=("model",),
            reason="A variant seed requires an unrealized variant template.",
        ),)

    def materialize(value, seed, replica):
        if isinstance(value, ExecutableGraph):
            return value
        return realize_graph(value, initialization_key=model_initialization_key(seed, replica), artifact_provider=artifacts)

    try:
        if isinstance(source, InitialModelSource):
            if template is None:
                lowered = lower_model_document(source.document, registry.components)
                prototypes = declared_model_input_prototypes(source.document)
                template = resolve_graph(
                    GraphDocument(graph=lowered.graph), registry.components,
                    {
                        target: prototypes[name]
                        for name, target in lowered.graph.input_bindings.items()
                        if name in prototypes
                    },
                )
            executable = materialize(variant or template, source.seed if variant_seed is None else variant_seed, "0")
            return ReconstructedModel(executable, source, ("0",), (executable.graph,))

        if slot is None:
            slot = SemanticModelSlot.open_store(artifacts, source.tree, source.encoding, components=registry.components)
        elif (slot.tree, slot.encoding) != (source.tree, source.encoding):
            raise ModelCheckpointError("/model", "model slot differs from its authenticated source")
        definition = source.initial
        if isinstance(source, ImportedModelWeights) and template is not None:
            graph = template.resolved.graph if isinstance(template, ExecutableGraph) else template.graph
            for port in definition.document.ports.inputs:
                if port.default is None:
                    continue
                relay = model_input_relay(port.id)
                archived, paired = slot.graph.nodes.get(relay), graph.nodes.get(relay)
                if archived is not None and paired is not None and archived.type != paired.type:
                    # Authenticate the original binding before restoring values into the Task's binding.
                    variant = variant or template
                    template = None
                    break
        stored = graph_at_model_precision(slot.graph) if template is None else slot.graph
        if template is None and variant is not None and not isinstance(source, ImportedModelWeights):
            paired = variant.resolved.graph if isinstance(variant, ExecutableGraph) else variant.graph
            if paired == stored:
                template, variant = variant, None
        if template is None:
            graph = stored
            if isinstance(source, ImportedModelWeights):
                graph = lower_model_document(
                    definition.document, registry.components, supplied_inputs=frozenset(graph.input_bindings),
                ).graph
            prototypes = declared_model_input_prototypes(definition.document)
            template = resolve_graph(
                GraphDocument(graph=graph), registry.components,
                {target: prototypes[name] for name, target in graph.input_bindings.items() if name in prototypes},
            )
        overrides = source_overrides or {}
        precision: ModelSlotPrecision = "exact"
        decoded = None
        if isinstance(source, ImportedModelWeights):
            decoded = read_fitted_imported_replicas(definition.document, slot)
            target = variant or template
            graph = target.resolved.graph if isinstance(target, ExecutableGraph) else target.graph
            overrides = _imported_source_overrides(slot.graph, graph, registry.components) | overrides
        elif isinstance(source, SynthesizedModelSource):
            precision = "synthesized"
        ids = slot.replica_ids
        if len(ids) != 1 and (isinstance(template, ExecutableGraph) or isinstance(variant, ExecutableGraph)):
            raise ModelCheckpointError("/model/replicas", "replica restore requires an unrealized template")
        sources = tuple(materialize(template, definition.seed, replica) for replica in ids)
        targets = sources if variant is None else tuple(
            materialize(variant, definition.seed if variant_seed is None else variant_seed, replica) for replica in ids
        )
        graphs = slot.restore_all(
            tuple(source.graph for source in sources),
            precision=precision, decoded=decoded,
            targets=None if variant is None and not overrides else tuple(
                ModelRestoreTarget(target.resolved.graph, target.graph, overrides, fresh) for target in targets
            ),
        )
        return ReconstructedModel(
            replace(targets[0], graph=graphs[0]), source, ids, graphs,
        )
    except ModelCompilationProblem as error:
        return (Problem(
            code=ProblemCode.STRUCTURE, path=("model", *error.address.stored_path()),
            reason=str(error), model_address=error.address,
        ),)
    except GraphCompilationError as error:
        return tuple(
            Problem(
                code=ProblemCode.STRUCTURE,
                path=("model", *json_pointer_parts(item.source_anchor.authored_path)),
                reason=item.observed_condition,
            )
            for item in error.record.diagnostics
        )
    except ModelCheckpointError as error:
        return (Problem(code=ProblemCode.STRUCTURE, path=json_pointer_parts(error.path), reason=str(error)),)


def prepare_model_task(
    source: ModelSource,
    task: TaskSource,
    *,
    registry: ApplicationRegistryBundle,
    artifacts: ImmutableArtifactBlobProvider,
    objective: ObjectiveDocument | None = None,
    objective_use: ObjectiveUse = ObjectiveUse.TRAIN,
    input_bindings: Mapping[str, str | None] | None = None,
    graph_override: EvaluatedGraph | None = None,
    input_driver: InputDriver | None = None,
) -> PreparedModelTask | tuple[Problem, ...]:
    """Pair a source with task-derived prototypes and its optional objective.

    Saved values restore onto the graph that produced them and carry to the paired one: an input that either pairing
    drives may be a constant of the other.
    """
    definition = source if isinstance(source, InitialModelSource) else source.initial
    resolved = resolve_trial_execution(
        definition.document, task, registry.components, registry.expression_functions,
        python_tasks=registry.python_tasks, objective=objective, objective_use=objective_use,
        input_bindings=input_bindings, graph_override=graph_override, input_driver=input_driver,
    )
    if isinstance(resolved, tuple):
        return resolved
    carried = not isinstance(source, InitialModelSource)
    model = reconstruct_model(
        source, registry=registry, artifacts=artifacts,
        template=None if carried else resolved.graph, variant=resolved.graph if carried else None,
    )
    if isinstance(model, tuple):
        return model
    return PreparedModelTask(model, PreparedTrialExecution(
        model.executable, resolved.execution, resolved.objective, resolved.lowered, resolved.task_source, resolved.graph,
        resolved.signal_scope, resolved.retained_state, resolved.rollout_outputs, resolved.model,
    ))
